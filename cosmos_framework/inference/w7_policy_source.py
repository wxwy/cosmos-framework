"""Optional owner-side evidence from the committed native Policy response."""

import json
import logging
import os
import stat
from collections import deque
from contextvars import ContextVar
from hashlib import sha256
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic_ns

from .robocasa_m3_prediction import is_sha, model_context, receipt_ref

_CAPTURE = ContextVar("w7_policy_capture", default=None)
MAX_IMAGES = 8
MAX_IMAGE_BYTES = 32 << 20
MAX_PACKET = 16 << 10
MAX_STORE_BYTES = 256 << 20
LEASE_NS = 2_000_000_000
NATIVE_INPUT_FLAG = "PSM_W7_NATIVE_INPUT_CAPTURE"
NATIVE_STATUS = "native_input_status.json"
NATIVE_DRAIN_S = 0.5


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode()


def digest(data):
    return sha256(data).hexdigest()


def row_key(response):
    return digest(canonical([
        digest(canonical(response["assignment"])), digest(response["request_key"].encode("utf-8")),
        response["payload_sha256"], response["native_batch"]["id"], response["native_batch"]["index"],
    ]))


def owner_png_name(response, source, view):
    # A later transaction may reuse exactly this retained owner on a cache hit.
    # Neither a different Episode/assignment nor a later frame can claim it.
    identity = [response["assignment"], source["native_scene_id"], source["native_episode_id"],
                view["view_id"], view["owner_frame"], view["png_sha256"]]
    return digest(canonical(identity)) + ".png"


def private_directory(value):
    path = Path(value)
    details = path.stat(follow_symlinks=False)
    if (not path.is_absolute() or path.resolve(strict=True) != path or not stat.S_ISDIR(details.st_mode)
            or details.st_uid != os.getuid() or details.st_mode & 0o077):
        raise ValueError("W7 owner directory must be an absolute private directory")
    return path


def observed_png(image, expected):
    # Called only after the existing owner has verified these exact PNG bytes.
    photos = _CAPTURE.get()
    if photos is not None and expected not in photos and len(photos) < MAX_IMAGES:
        if sum(map(len, photos.values())) + len(image) <= MAX_IMAGE_BYTES:
            photos[expected] = image


class CapturedInputs:
    def __init__(self, *, native_inputs=False):
        self.native_inputs = native_inputs
        self.photos = {}
        self.rows = ()

    def __enter__(self):
        self.token = _CAPTURE.set(None if self.native_inputs else self.photos)
        return self

    def __exit__(self, *args):
        _CAPTURE.reset(self.token)

    def snapshot_batch(self, reqs, batch, video_key):
        """Own the consumed state and first-frame digest before model generation."""
        rows = []
        for i, req in enumerate(reqs):
            row = None
            try:
                verified = model_context(req).verified
                ticket = verified["ticket"]
                row = {
                    "schema": "psm_policy_native_input_evidence_v1",
                    "status": "incomplete",
                    "identity": {
                        **{k: verified["scope"][k] for k in ("run_id", "scene_id", "episode_id")},
                        **{k: ticket[k] for k in ("F", "request_key", "payload_sha256", "lease_identity_sha256")},
                        "S": verified["available_publication"]["S"],
                    },
                    "policy_session_id": ticket["policy_session_id"],
                    "server_epoch": ticket["server_epoch"],
                }
                state = batch["action"][i][0][0, :15].detach()
                frame = batch[video_key][i][0][:, 0].detach()
                if (
                    state.device.type != "cpu" or str(state.dtype) != "torch.float32" or tuple(state.shape) != (15,)
                    or frame.device.type != "cpu" or str(frame.dtype) != "torch.uint8"
                    or frame.ndim != 3 or frame.shape[0] != 3 or frame.numel() == 0
                ):
                    raise ValueError("unexpected native input tensor layout")
                state_array = state.numpy().astype("<f4", copy=True)
                state_bytes = state_array.tobytes()
                values = state_array.tolist()
                # Reject nonfinite diagnostic values without changing the model batch.
                canonical(values)
                frame_bytes = frame.numpy().tobytes(order="C")
                row.update(
                    status="captured",
                    state15={
                        "dtype": "<f4", "shape": [15], "values": values,
                        "bytes_hex": state_bytes.hex(), "sha256": digest(state_bytes),
                    },
                    first_frame={
                        "dtype": "uint8", "shape": list(frame.shape), "layout": "CHW",
                        "channel_order": "RGB", "sha256": digest(frame_bytes),
                    },
                )
            except Exception:
                if row is not None:
                    row["fault"] = "batch_snapshot_unavailable"
            rows.append(row)
        self.rows = tuple(rows)

    def bind(self, reqs, preps, condition_runtime, seed):
        if self.native_inputs:
            for req, row in zip(reqs, self.rows):
                if row is None:
                    continue
                try:
                    condition = model_context(req).condition
                    identity = row["identity"]
                    if (
                        condition["ticket"]["request_key"] != identity["request_key"]
                        or condition["ticket"]["payload_sha256"] != identity["payload_sha256"]
                        or condition["g2_identity"]["decision_frame"] != identity["F"]
                        or condition["g2_identity"]["logical_state_frame"] != identity["S"]
                        or not is_sha(condition["effective_text_sha256"])
                    ):
                        raise ValueError("different actual Policy condition")
                    row["effective_text_sha256"] = condition["effective_text_sha256"]
                except Exception:
                    row.update(status="incomplete", fault=row.get("fault", "actual_condition_unavailable"))
            return
        try:
            sources = condition_runtime.last_request_sources if condition_runtime is not None else (None,) * len(reqs)
            self.rows = tuple(self._row(req, prep, source, condition_runtime, seed)
                              for req, prep, source in zip(reqs, preps, sources, strict=True))
        except Exception:
            self.rows = ()

    @staticmethod
    def _row(req, prep, snapshot, runtime, seed):
        g2 = req.get("g2") or {}
        identity = g2.get("identity") or {}
        views = []
        if snapshot is not None:
            signature = snapshot.signature
            for identity_view, projection, kind in zip(signature.views, signature.projections, signature.view_types, strict=True):
                identifier = identity_view.view_id
                views.append({
                    "view_id": identifier, "owner_frame": identity_view.image_owner_frame,
                    "variant": "w_rbs" if identifier.endswith("_w_rbs") else "clean",
                    "request_variant": kind[-1], "png_sha256": identity_view.content_version,
                    "projection_id": getattr(projection, "projection_id", None),
                    "geometry_version": identity_view.geometry_version, "membership_version": identity_view.membership_version,
                })
        return {
            "family": runtime.profile if runtime is not None else "g1",
            "actor_instruction": req["prompt"], "effective_instruction": prep["augmented_prompt"],
            "recipe_id": prep.get("g2_text_recipe_id"), "seed": seed,
            "state15_recipe_id": identity.get("state15_recipe_id"),
            "task_binding_id": identity.get("task_binding_id"),
            "decision_frame": identity.get("decision_frame"), "S": identity.get("logical_state_frame"),
            "native_scene_id": identity.get("scene_id"), "native_episode_id": identity.get("episode_id"),
            "views_manifest_sha256": (g2.get("spatial_source") or {}).get("sha256"), "views": views,
        }


class PolicyWitness:
    """One isolated bounded writer. Existing transaction responses carry no W7 fields."""

    @classmethod
    def configured(cls):
        path = os.environ.get("PSM_W7_POLICY_AUTHORITY")
        if path is None:
            return None
        try:
            return cls(private_directory(path), native_inputs=os.environ.get(NATIVE_INPUT_FLAG) == "1")
        except (OSError, ValueError):
            return None

    def __init__(self, path, *, native_inputs=False):
        self.path = path
        self.native_inputs = native_inputs
        self._native_faults = set()
        self._native_rows = 0
        self.pending = deque()
        self.pending_images = self.pending_bytes = 0
        self.lock = Lock()
        self.wake = Event()
        self.closing = False
        self.bytes_written = sum(file.stat().st_size for file in path.iterdir() if file.is_file())
        self.thread = Thread(target=self._write, name="w7-policy-evidence", daemon=True)
        self.thread.start()

    def offer(self, caches, captured):
        if captured is None or len(captured.rows) != len(caches):
            if self.native_inputs:
                self._native_faults.add("missing_committed_inputs")
            return
        size = sum(map(len, captured.photos.values()))
        count = len(captured.photos)
        if not self.lock.acquire(False):
            if self.native_inputs:
                self._native_faults.add("queue_unavailable")
            return
        try:
            if self.closing or len(self.pending) >= 4:
                if self.native_inputs:
                    self._native_faults.add("queue_unavailable")
                return
            if self.pending_images + count > MAX_IMAGES or self.pending_bytes + size > MAX_IMAGE_BYTES:
                # Preserve the identity receipt even if source bytes could not be retained.
                captured.photos = {}
                count = size = 0
            self.pending.append((tuple(caches), captured, str(monotonic_ns()), count, size))
            self.pending_images += count
            self.pending_bytes += size
            self.wake.set()
        finally:
            self.lock.release()

    def close(self):
        self.closing = True
        self.wake.set()
        if self.native_inputs:
            self.thread.join(NATIVE_DRAIN_S)

    def _write_native_row(self, cache, response, row, index, size, committed_ns):
        from .robocasa_session_transactions import digest as lease_digest

        identity = row["identity"]
        assignment = response["assignment"]
        batch = response["native_batch"]
        if (
            (response["request_key"], response["payload_sha256"], response["frontier"])
            != (identity["request_key"], identity["payload_sha256"], identity["F"])
            or response["m3_prediction"]["run_id"] != identity["run_id"]
            or lease_digest(assignment) != identity["lease_identity_sha256"]
            or (assignment["episode_id"], assignment["session_id"], assignment["server_epoch"])
            != (identity["episode_id"], row["policy_session_id"], row["server_epoch"])
            or (batch["index"], batch["size"]) != (index, size)
        ):
            raise ValueError("native input belongs to another committed response")
        key = row_key(response)
        record = {
            "row_key": key, "response_sha256": digest(canonical(response)), "committed_ns": committed_ns,
            "input": {
                **row, "native_batch": {k: batch[k] for k in ("id", "index", "size")},
                "committed_response_sha256": digest(cache.body),
                "model_publication_ref": receipt_ref(response["model_publication_ref"]),
            },
            "retained_png_sha256": [],
        }
        packet = canonical(record)
        if len(packet) > MAX_PACKET:
            raise ValueError("native input exceeds the Policy witness packet budget")
        target = self.path / (key + ".json")
        if target.is_file():
            previous = json.loads(target.read_bytes())
            if canonical({**previous, "committed_ns": committed_ns}) != packet:
                raise ValueError("conflicting committed native input")
            return
        self._save(target.name, packet)
        self._native_rows += 1
        if row["status"] != "captured":
            self._native_faults.add("incomplete_snapshot")

    def _seal_native_status(self):
        try:
            self._save(NATIVE_STATUS, canonical({
                "schema": "psm_policy_native_input_status_v1",
                "status": "incomplete" if self._native_faults or not self._native_rows else "complete",
                "rows": self._native_rows,
                "faults": sorted(self._native_faults),
            }))
        except Exception:
            logging.getLogger(__name__).warning("Native Policy input evidence status was not persisted")

    def _save(self, name, data):
        target = self.path / name
        if target.exists():
            if target.read_bytes() != data:
                raise ValueError("conflicting owner evidence")
            return
        if self.bytes_written + len(data) > MAX_STORE_BYTES:
            raise ValueError("W7 Policy witness budget")
        stage = self.path / ("." + name + ".tmp")
        try:
            with stage.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(stage, target)
            directory = os.open(self.path, os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
            self.bytes_written += len(data)
        finally:
            stage.unlink(missing_ok=True)

    def _write(self):
        while True:
            with self.lock:
                item = self.pending.popleft() if self.pending else None
                if item is None:
                    self.wake.clear()
                drained = item is None and self.closing
            if item is None:
                if drained:
                    if self.native_inputs:
                        self._seal_native_status()
                    return
                self.wake.wait()
                continue
            caches, captured, committed_ns, image_count, image_bytes = item
            try:
                if self.native_inputs:
                    for i, (cache, row) in enumerate(zip(caches, captured.rows, strict=True)):
                        try:
                            self._write_native_row(cache, json.loads(cache.body), row, i, len(caches), committed_ns)
                        except Exception:
                            self._native_faults.add("native_row_unavailable")
                    continue
                for item, row in zip(caches, captured.rows, strict=True):
                    response = json.loads(item.body)
                    key = row_key(response)
                    retained = set()
                    for view in row["views"]:
                        name = owner_png_name(response, row, view)
                        if (self.path / name).is_file():
                            retained.add(view["png_sha256"])
                            continue
                        image = captured.photos.get(view["png_sha256"])
                        if image is None or monotonic_ns() >= int(committed_ns) + LEASE_NS:
                            continue
                        try:
                            self._save(name, image)
                            if monotonic_ns() >= int(committed_ns) + LEASE_NS:
                                (self.path / name).unlink()
                                self.bytes_written -= len(image)
                                continue
                        except (OSError, ValueError):
                            continue
                        retained.add(view["png_sha256"])
                    evidence = canonical({
                        "row_key": key, "response_sha256": digest(canonical(response)), "committed_ns": committed_ns,
                        "input": row, "retained_png_sha256": sorted(retained),
                    })
                    if len(evidence) <= MAX_PACKET:
                        self._save(key + ".json", evidence)
            except (OSError, ValueError, TypeError, AttributeError, KeyError):
                # The verified result already committed. The missing receipt stays a recording gap.
                continue
            finally:
                with self.lock:
                    self.pending_images -= image_count
                    self.pending_bytes -= image_bytes
