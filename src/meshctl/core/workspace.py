"""The ``.meshwork/`` workspace: revisions, history state and storage paths.

Layout::

    .meshwork/
      config.json             source file, units, creation time
      state.json              head revision, redo stack, next revision id
      revs/<n>/mesh.npz       float32 vertices (+ faces when topology changed), or only the
                              vertices that moved since the parent (a delta revision)
      revs/<n>/meta.json      command, args, parent, deltas, topology flags, result summary
      revs/<n>/patch.json     the edit batch that produced revision n (if any)
      revs/<n>/remap.npy      old -> new vertex IDs (-1 = removed) when n renumbered vertices
      revs/<n>/stats.json     cached results for n (info, validation)
      revs/<n>/shells.npz     cached per-shell orientation state (vertex labels live with the
                              revision that owns the faces)
      selections/<name>.json  named selections
      renders/                default output folder for images and their sidecars
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from .errors import MeshctlError, NotFoundError, UsageError
from .mesh import IntArray, Mesh
from .validate import ShellState, shell_state

DEFAULT_DIRNAME = ".meshwork"
# A delta revision stores only moved vertices; every this many deltas a full copy is written.
MAX_DELTA_CHAIN = 16
# Above this share of moved vertices a full copy is smaller than a delta.
MAX_DELTA_FRACTION = 0.25


def now_iso() -> str:
    """Current UTC time in ISO 8601 with seconds precision."""
    return datetime.now(UTC).replace(microsecond=0).isoformat()


class Lock(BaseModel):
    """Anatomy lock: how far edits may take the surface from a reference revision."""

    max_deviation: float
    reference: int
    protect: list[str] = Field(default_factory=list)


class Config(BaseModel):
    """Workspace-wide settings."""

    version: int = 1
    source: str
    units: str = "mm"
    created: str
    lock: Lock | None = None


class State(BaseModel):
    """Mutable history pointer."""

    head: int = 0
    redo: list[int] = Field(default_factory=list)
    next_rev: int = 1


class RevisionMeta(BaseModel):
    """Metadata stored next to every revision snapshot."""

    rev: int
    parent: int | None
    command: str
    args: dict[str, Any] = Field(default_factory=dict)
    timestamp: str
    n_vertices: int
    n_faces: int
    vertex_delta: int = 0
    face_delta: int = 0
    topology_changed: bool = False
    ids_remapped: bool = False
    faces_rev: int
    # Revision holding the full vertex array this one is a delta on (None: it holds its own).
    vertices_rev: int | None = None
    delta_chain: int = 0
    result: dict[str, Any] = Field(default_factory=dict)


def _check_float32(mesh: Mesh) -> None:
    """Workspace vertices must be float32-representable (what STL stores and the gate checked)."""
    if not np.array_equal(mesh.vertices.astype(np.float32), mesh.vertices):
        raise ValueError("vertex coordinates must be float32-representable")


def _relabel(st: ShellState, labels: IntArray) -> ShellState:
    """Express ``st`` in the shell numbering of ``labels`` (same shells, other numbering)."""
    used = labels >= 0
    order = np.zeros(st.n, dtype=np.int64)
    order[labels[used]] = st.vlabel[used]
    return ShellState(
        labels, st.volume[order], st.depth[order], st.bmin[order], st.bmax[order], st.ref[order]
    )


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


class Workspace:
    """Handle to an existing workspace directory."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._meta_cache: dict[int, RevisionMeta] = {}

    # ------------------------------------------------------------------ creation / opening

    @classmethod
    def create(cls, root: Path, mesh: Mesh, source: Path, units: str, force: bool) -> Workspace:
        """Create a fresh workspace with ``mesh`` as revision 0 (vertices must be float32)."""
        _check_float32(mesh)
        if root.exists():
            if not force:
                raise UsageError(f"workspace {root} already exists (use --force to replace it)")
            shutil.rmtree(root)
        (root / "revs").mkdir(parents=True)
        (root / "selections").mkdir()
        (root / "renders").mkdir()
        ws = cls(root)
        cfg = Config(source=str(source.resolve()), units=units, created=now_iso())
        _write_json(root / "config.json", cfg.model_dump())
        ws._write_revision(
            mesh,
            RevisionMeta(
                rev=0,
                parent=None,
                command="init",
                args={"input": str(source)},
                timestamp=now_iso(),
                n_vertices=mesh.n_vertices,
                n_faces=mesh.n_faces,
                topology_changed=True,
                faces_rev=0,
            ),
            patch=None,
        )
        ws.save_state(State(head=0, redo=[], next_rev=1))
        return ws

    @classmethod
    def open(cls, root: Path) -> Workspace:
        """Open an existing workspace or raise :class:`NotFoundError`."""
        if not (root / "state.json").is_file():
            raise NotFoundError(f"no workspace at {root} (run `meshctl init <input.stl>` first)")
        return cls(root)

    # ------------------------------------------------------------------ paths and settings

    @property
    def selections_dir(self) -> Path:
        """Folder holding named selections."""
        return self.root / "selections"

    @property
    def renders_dir(self) -> Path:
        """Default output folder for renders."""
        path = self.root / "renders"
        path.mkdir(exist_ok=True)
        return path

    def config(self) -> Config:
        """Workspace settings."""
        return Config.model_validate_json((self.root / "config.json").read_text())

    def save_config(self, config: Config) -> None:
        """Persist workspace settings."""
        _write_json(self.root / "config.json", config.model_dump())

    def state(self) -> State:
        """Current history pointer."""
        return State.model_validate_json((self.root / "state.json").read_text())

    def save_state(self, state: State) -> None:
        """Persist the history pointer."""
        _write_json(self.root / "state.json", state.model_dump())

    @property
    def head(self) -> int:
        """Current revision id."""
        return self.state().head

    # ------------------------------------------------------------------ revisions

    def _rev_dir(self, rev: int) -> Path:
        return self.root / "revs" / str(rev)

    def exists(self, rev: int) -> bool:
        """Whether revision ``rev`` exists."""
        return (self._rev_dir(rev) / "meta.json").is_file()

    def meta(self, rev: int) -> RevisionMeta:
        """Metadata of revision ``rev``."""
        if rev not in self._meta_cache:
            path = self._rev_dir(rev) / "meta.json"
            if not path.is_file():
                raise NotFoundError(f"revision {rev} does not exist")
            self._meta_cache[rev] = RevisionMeta.model_validate_json(path.read_text())
        return self._meta_cache[rev]

    def revisions(self) -> list[RevisionMeta]:
        """All revisions ordered by id."""
        ids = sorted(int(p.name) for p in (self.root / "revs").iterdir() if p.name.isdigit())
        return [self.meta(r) for r in ids]

    def resolve(self, rev: int | None) -> int:
        """``None`` means head; otherwise check the revision exists."""
        if rev is None:
            return self.head
        self.meta(rev)
        return rev

    def load(self, rev: int | None = None) -> Mesh:
        """Load the mesh of ``rev`` (default: head)."""
        r = self.resolve(rev)
        meta = self.meta(r)
        key = r if meta.vertices_rev is None else meta.vertices_rev
        with np.load(self._rev_dir(key) / "mesh.npz") as data:
            vertices = np.asarray(data["vertices"], dtype=np.float64)
        if key != r:
            chain = self.ancestors(r)
            for d in reversed(chain[: chain.index(key)]):
                with np.load(self._rev_dir(d) / "mesh.npz") as data:
                    vertices[data["moved_ids"]] = data["moved_xyz"]
        with np.load(self._rev_dir(meta.faces_rev) / "mesh.npz") as data:
            faces = data["faces"]
        return Mesh(vertices, faces)

    def _write_revision(
        self,
        mesh: Mesh,
        meta: RevisionMeta,
        patch: Any | None,
        moved: IntArray | None = None,
        old_to_new: IntArray | None = None,
    ) -> None:
        final = self._rev_dir(meta.rev)
        tmp = final.with_name(f".tmp-{meta.rev}")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        # Uncompressed (fastest to load); faces only when this revision changed topology.
        arrays: dict[str, Any] = {}
        if moved is not None:
            arrays["moved_ids"] = moved.astype(np.int32)
            arrays["moved_xyz"] = mesh.vertices[moved].astype(np.float32)
        else:
            arrays["vertices"] = mesh.vertices.astype(np.float32)
        if meta.faces_rev == meta.rev:
            arrays["faces"] = mesh.faces
        np.savez(tmp / "mesh.npz", **arrays)
        if old_to_new is not None:
            np.save(tmp / "remap.npy", old_to_new.astype(np.int32))
        if patch is not None:
            (tmp / "patch.json").write_text(json.dumps(patch))
        (tmp / "meta.json").write_text(meta.model_dump_json(indent=1))
        os.replace(tmp, final)

    def commit(
        self,
        mesh: Mesh,
        command: str,
        args: dict[str, Any],
        *,
        topology_changed: bool,
        ids_remapped: bool = False,
        result: dict[str, Any] | None = None,
        patch: Any | None = None,
        parent_mesh: Mesh | None = None,
        old_to_new: IntArray | None = None,
        shells: ShellState | None = None,
        validation: dict[str, Any] | None = None,
    ) -> RevisionMeta:
        """Write ``mesh`` as a new child of head, move head to it and clear the redo stack.

        With ``parent_mesh`` (the head mesh) an edit that kept the topology is stored as a delta.
        ``old_to_new`` is saved when vertices were renumbered; ``shells`` and ``validation`` seed
        the new revision's caches.
        """
        _check_float32(mesh)
        state = self.state()
        parent = self.meta(state.head)
        rev = state.next_rev
        moved: IntArray | None = None
        vertices_rev: int | None = None
        chain = 0
        if (
            not topology_changed
            and parent_mesh is not None
            and parent.delta_chain + 1 < MAX_DELTA_CHAIN
            and parent_mesh.n_vertices == mesh.n_vertices
        ):
            changed = np.flatnonzero((parent_mesh.vertices != mesh.vertices).any(axis=1))
            if len(changed) <= MAX_DELTA_FRACTION * mesh.n_vertices:
                moved = changed
                vertices_rev = parent.rev if parent.vertices_rev is None else parent.vertices_rev
                chain = parent.delta_chain + 1
        meta = RevisionMeta(
            rev=rev,
            parent=parent.rev,
            command=command,
            args=args,
            timestamp=now_iso(),
            n_vertices=mesh.n_vertices,
            n_faces=mesh.n_faces,
            vertex_delta=mesh.n_vertices - parent.n_vertices,
            face_delta=mesh.n_faces - parent.n_faces,
            topology_changed=topology_changed,
            ids_remapped=ids_remapped,
            faces_rev=rev if topology_changed else parent.faces_rev,
            vertices_rev=vertices_rev,
            delta_chain=chain,
            result=result or {},
        )
        self._write_revision(mesh, meta, patch, moved, old_to_new if ids_remapped else None)
        if shells is not None:
            self.save_shells(rev, shells)
        if validation is not None:
            self.update_stats(rev, validation=validation)
        self.save_state(State(head=rev, redo=[], next_rev=rev + 1))
        return meta

    # ------------------------------------------------------------------ per-revision caches

    def rev_file(self, rev: int, name: str) -> Path:
        """Path of a cache file kept with revision ``rev``."""
        return self._rev_dir(rev) / name

    def stats(self, rev: int) -> dict[str, Any]:
        """Cached results for ``rev`` (revisions are immutable, so entries never go stale)."""
        path = self._rev_dir(rev) / "stats.json"
        return json.loads(path.read_text()) if path.is_file() else {}

    def update_stats(self, rev: int, **entries: Any) -> None:
        """Add or replace cached entries for ``rev``."""
        data = self.stats(rev)
        data.update(entries)
        _write_json(self._rev_dir(rev) / "stats.json", data)

    def remap(self, rev: int) -> IntArray | None:
        """Old -> new vertex IDs of a renumbering revision, if recorded."""
        path = self._rev_dir(rev) / "remap.npy"
        return np.load(path).astype(np.int64) if path.is_file() else None

    def save_shells(self, rev: int, st: ShellState) -> None:
        """Cache the shell state of ``rev``."""
        labels = self._rev_dir(self.meta(rev).faces_rev) / "vlabel.npy"
        if not labels.is_file():
            np.save(labels, st.vlabel.astype(np.int32))
        np.savez(
            self._rev_dir(rev) / "shells.npz",
            volume=st.volume,
            depth=st.depth,
            bmin=st.bmin,
            bmax=st.bmax,
            ref=st.ref,
        )

    def shell_state(self, rev: int, mesh: Mesh | None = None) -> ShellState:
        """Shell state of ``rev`` from the cache, computing and caching it if needed."""
        meta = self.meta(rev)
        small = self._rev_dir(rev) / "shells.npz"
        labels = self._rev_dir(meta.faces_rev) / "vlabel.npy"
        if small.is_file() and labels.is_file():
            with np.load(small) as d:
                return ShellState(
                    np.load(labels).astype(np.int64),
                    d["volume"],
                    d["depth"],
                    d["bmin"],
                    d["bmax"],
                    d["ref"],
                )
        st = shell_state(mesh if mesh is not None else self.load(rev))
        if labels.is_file():
            # Keep the labelling the faces' owner revision already published.
            st = _relabel(st, np.load(labels).astype(np.int64))
        self.save_shells(rev, st)
        return st

    # ------------------------------------------------------------------ history navigation

    def undo(self) -> tuple[int, int]:
        """Move head to its parent; returns ``(old_head, new_head)``."""
        state = self.state()
        parent = self.meta(state.head).parent
        if parent is None:
            raise MeshctlError("nothing to undo: head is the initial revision")
        self.save_state(State(head=parent, redo=[*state.redo, state.head], next_rev=state.next_rev))
        return state.head, parent

    def redo(self) -> tuple[int, int]:
        """Re-apply the most recently undone revision; returns ``(old_head, new_head)``."""
        state = self.state()
        if not state.redo:
            raise MeshctlError("nothing to redo")
        target = state.redo[-1]
        self.save_state(State(head=target, redo=state.redo[:-1], next_rev=state.next_rev))
        return state.head, target

    def checkout(self, rev: int) -> tuple[int, int]:
        """Point head at any existing revision (clears the redo stack)."""
        state = self.state()
        self.meta(rev)
        self.save_state(State(head=rev, redo=[], next_rev=state.next_rev))
        return state.head, rev

    def ancestors(self, rev: int) -> list[int]:
        """``[rev, parent, grandparent, ..., 0]``."""
        out = [rev]
        while (p := self.meta(out[-1]).parent) is not None:
            out.append(p)
        return out

    def path(self, a: int, b: int) -> tuple[int, list[int]]:
        """Lowest common ancestor of ``a`` and ``b`` and the revisions strictly below it on the
        tree path between them."""
        anc_a = self.ancestors(a)
        anc_b = self.ancestors(b)
        set_b = set(anc_b)
        lca = next(r for r in anc_a if r in set_b)
        below = anc_a[: anc_a.index(lca)] + anc_b[: anc_b.index(lca)]
        return lca, below
