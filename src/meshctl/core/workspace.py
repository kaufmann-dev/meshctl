"""The ``.meshwork/`` workspace: revisions, history state and storage paths.

Layout::

    .meshwork/
      config.json             source file, units, creation time
      state.json              head revision, redo stack, next revision id
      revs/<n>/mesh.npz       vertices (+ faces when topology changed) for revision n
      revs/<n>/meta.json      command, args, parent, deltas, topology flags, result summary
      revs/<n>/patch.json     the edit batch that produced revision n (if any)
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
from .mesh import Mesh

DEFAULT_DIRNAME = ".meshwork"


def now_iso() -> str:
    """Current UTC time in ISO 8601 with seconds precision."""
    return datetime.now(UTC).replace(microsecond=0).isoformat()


class Config(BaseModel):
    """Workspace-wide settings."""

    version: int = 1
    source: str
    units: str = "mm"
    created: str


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
    result: dict[str, Any] = Field(default_factory=dict)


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
        """Create a fresh workspace with ``mesh`` as revision 0."""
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
        with np.load(self._rev_dir(r) / "mesh.npz") as data:
            vertices = data["vertices"]
        with np.load(self._rev_dir(meta.faces_rev) / "mesh.npz") as data:
            faces = data["faces"]
        return Mesh(vertices, faces)

    def _write_revision(self, mesh: Mesh, meta: RevisionMeta, patch: Any | None) -> None:
        final = self._rev_dir(meta.rev)
        tmp = final.with_name(f".tmp-{meta.rev}")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        # Uncompressed (fastest to load); faces only when this revision changed topology.
        if meta.faces_rev == meta.rev:
            np.savez(tmp / "mesh.npz", vertices=mesh.vertices, faces=mesh.faces)
        else:
            np.savez(tmp / "mesh.npz", vertices=mesh.vertices)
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
    ) -> RevisionMeta:
        """Write ``mesh`` as a new child of head, move head to it and clear the redo stack."""
        state = self.state()
        parent = self.meta(state.head)
        rev = state.next_rev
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
            result=result or {},
        )
        self._write_revision(mesh, meta, patch)
        self.save_state(State(head=rev, redo=[], next_rev=rev + 1))
        return meta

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
