"""
The library versions and sources (metadata version, git commit, dirty flag) stamped into twin provenance, which must
identify the code that made a twin when the libraries are source checkouts (PyAutoLens#859).
"""

import importlib.metadata
import json
import shutil
import subprocess
import sys
import types

import pytest

import autolens as al
from autolens.twins import _util

DEV_STAMP = "9999.0.0.dev0"
UNKNOWN = {"distribution": None, "commit": None, "dirty": None}

requires_git = pytest.mark.skipif(
    shutil.which("git") is None, reason="git is not installed"
)


@pytest.fixture(autouse=True)
def make_isolated(monkeypatch):
    """No cached git state, and no variables of an enclosing git process (a hook) or user configuration."""
    for name in _util.GIT_REPO_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    _util._commit_and_dirty_from.cache_clear()
    yield
    _util._commit_and_dirty_from.cache_clear()


def _git(directory, *args):
    return subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@test", *args],
        cwd=directory,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _package_in(directory, version="2026.8.17.1"):
    package = directory / "autolens"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(f'__version__ = "{version}"\n')
    return package


def _checkout_in(directory):
    """A git checkout holding a committed `autolens` package, returned with its commit."""
    package = _package_in(directory)
    _git(directory, "init", "--quiet")
    _git(directory, "add", ".")
    _git(directory, "commit", "--quiet", "-m", "first")
    return package, _git(directory, "rev-parse", "HEAD")


def _import_as_autolens(monkeypatch, package, distribution, version="2026.8.17.1"):
    """Make `package` the imported `autolens`, with `distribution` as the version of its installed metadata."""
    module = types.ModuleType("autolens")
    module.__file__ = str(package / "__init__.py")
    module.__version__ = version
    monkeypatch.setitem(sys.modules, "autolens", module)

    metadata_version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: distribution if name == "autolens" else metadata_version(name),
    )


@requires_git
def test__source_checkout__version_commit_and_dirty(monkeypatch, tmp_path):
    package, commit = _checkout_in(tmp_path / "checkout")
    _import_as_autolens(monkeypatch, package, distribution=DEV_STAMP)

    # The development stamp of the metadata is not the version.
    assert _util.library_versions()["autolens"] == "2026.8.17.1"
    assert _util.library_sources()["autolens"] == {
        "distribution": DEV_STAMP,
        "commit": commit,
        "dirty": False,
    }

    # A file outside the package is not the code of the library; a modified or an untracked file inside it is.
    (tmp_path / "checkout" / "notes.txt").write_text("notes")
    _util._commit_and_dirty_from.cache_clear()
    assert _util.library_sources()["autolens"]["dirty"] is False

    (package / "new_module.py").write_text("x = 1\n")
    _util._commit_and_dirty_from.cache_clear()
    assert _util.library_sources()["autolens"]["dirty"] is True

    (package / "new_module.py").unlink()
    (package / "__init__.py").write_text("changed = True\n")
    _util._commit_and_dirty_from.cache_clear()
    source = _util.library_sources()["autolens"]
    assert source["commit"] == commit
    assert source["dirty"] is True


def test__installed_wheel__no_commit(monkeypatch, tmp_path):
    package = _package_in(tmp_path / "site-packages")
    _import_as_autolens(monkeypatch, package, distribution="2026.8.17.1")
    # Whatever is above the temporary directory is not searched.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))

    assert _util.library_versions()["autolens"] == "2026.8.17.1"
    assert _util.library_sources()["autolens"] == {
        "distribution": "2026.8.17.1",
        "commit": None,
        "dirty": None,
    }


@requires_git
@pytest.mark.parametrize("ignored", [True, False])
def test__installed_wheel_inside_another_checkout__not_its_commit(
    monkeypatch, tmp_path, ignored
):
    project = tmp_path / "project"
    _checkout_in(project)
    if ignored:
        (project / ".gitignore").write_text("venv\n")
    package = _package_in(project / "venv" / "site-packages")
    _import_as_autolens(monkeypatch, package, distribution="2026.8.17.1")

    source = _util.library_sources()["autolens"]
    assert source["commit"] is None
    assert source["dirty"] is None


@requires_git
def test__git_variables_of_another_repository__not_followed(monkeypatch, tmp_path):
    package, commit = _checkout_in(tmp_path / "checkout")
    (tmp_path / "other").mkdir()
    _git(tmp_path / "other", "init", "--quiet")
    _import_as_autolens(monkeypatch, package, distribution=DEV_STAMP)
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "other" / ".git"))

    assert _util.library_sources()["autolens"]["commit"] == commit


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("git"),
        PermissionError("git"),
        subprocess.TimeoutExpired("git", 1.0),
        subprocess.CalledProcessError(128, "git"),
    ],
)
def test__git_unavailable__none(monkeypatch, tmp_path, error):
    def run(*args, **kwargs):
        assert kwargs["timeout"] <= 5.0
        raise error

    package = _package_in(tmp_path)
    _import_as_autolens(monkeypatch, package, distribution=DEV_STAMP)
    monkeypatch.setattr(subprocess, "run", run)

    assert _util.library_versions()["autolens"] == "2026.8.17.1"
    assert _util.library_sources()["autolens"] == {
        "distribution": DEV_STAMP,
        "commit": None,
        "dirty": None,
    }


def test__missing_library__none(monkeypatch):
    # `None` in `sys.modules` makes the import raise.
    monkeypatch.setitem(sys.modules, "autofit", None)

    assert _util.library_versions()["autofit"] is None
    assert _util.library_sources()["autofit"] == UNKNOWN


@requires_git
def test__git__runs_once_per_process_and_does_not_write(monkeypatch, tmp_path):
    package, _ = _checkout_in(tmp_path / "checkout")
    _import_as_autolens(monkeypatch, package, distribution=DEV_STAMP)

    # The index holds a stale time stamp, which a plain `git status` would refresh by rewriting it.
    init = package / "__init__.py"
    init.touch()
    index = tmp_path / "checkout" / ".git" / "index"
    before = index.stat().st_mtime_ns, index.read_bytes()

    commands = []
    run = subprocess.run

    def counting_run(command, **kwargs):
        commands.append(command)
        return run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", counting_run)
    sources = _util.library_sources()
    total = len(commands)
    assert total > 0
    assert sources["autolens"]["dirty"] is False
    assert (index.stat().st_mtime_ns, index.read_bytes()) == before

    assert _util.library_sources() == sources
    assert len(commands) == total


def _reference_from(setup, tracer, provenance):
    return al.twins.ReferenceModel(tracer=tracer, setup=setup, provenance=provenance)


@pytest.fixture(name="setup")
def make_setup(masked_imaging_7x7):
    return al.twins.ObservationSetup.from_dataset(masked_imaging_7x7)


@requires_git
def test__reference_and_twin__carry_and_reload_sources(
    monkeypatch, tmp_path, setup, tracer_x2_plane_7x7
):
    package, commit = _checkout_in(tmp_path / "checkout")
    _import_as_autolens(monkeypatch, package, distribution=DEV_STAMP)
    # Its commit and dirty flag are `None`, which `al.from_dict` drops from dictionaries.
    monkeypatch.setitem(sys.modules, "autofit", None)

    from autolens.twins.reference import provenance_from

    provenance = provenance_from(lens_id="lens")
    assert provenance["versions"]["autolens"] == "2026.8.17.1"
    assert provenance["library_sources"]["autolens"]["commit"] == commit
    assert provenance["library_sources"]["autofit"] == UNKNOWN
    assert str(tmp_path) not in json.dumps(provenance)

    # The stand-in modules are for the record only: `al.from_json` below imports the real ones.
    monkeypatch.undo()

    reference = _reference_from(setup, tracer_x2_plane_7x7, provenance)
    assert al.from_dict(al.to_dict(reference)).provenance == reference.provenance

    simulated = al.twins.Twin.baseline(reference).simulate(seed=1)
    simulated.output_to(tmp_path / "simulated")
    with open(tmp_path / "simulated" / "twin.json") as f:
        twin_json = json.load(f)
    assert twin_json["versions"]["autolens"] == al.__version__
    assert set(twin_json["library_sources"]) == set(_util.SOURCED_DISTRIBUTIONS)
    assert twin_json["reference"] == reference.provenance

    reloaded = al.twins.SimulatedTwin.from_directory(tmp_path / "simulated")
    assert reloaded.twin.reference.provenance == reference.provenance


def test__files_written_before_sources__still_load(
    tmp_path, setup, tracer_x2_plane_7x7
):
    versions = {name: DEV_STAMP for name in _util.VERSIONED_DISTRIBUTIONS}
    versions.update(autonerves=None, python="3.12.3")
    reference = _reference_from(
        setup, tracer_x2_plane_7x7, {"lens_id": "lens", "versions": versions}
    )
    simulated = al.twins.Twin.baseline(reference).simulate(seed=1)

    reference.output_to(tmp_path / "reference")
    simulated.output_to(tmp_path / "simulated")

    # Take the files back to the old layout.
    path = tmp_path / "reference" / "provenance.json"
    provenance = json.loads(path.read_text())
    del provenance["library_sources"]
    path.write_text(json.dumps(provenance))

    path = tmp_path / "simulated" / "twin.json"
    twin_json = json.loads(path.read_text())
    del twin_json["library_sources"]
    del twin_json["reference"]["library_sources"]
    path.write_text(json.dumps(twin_json))

    # The recorded versions are kept as they were written, and the sources are not made up.
    for provenance in (
        al.twins.ReferenceModel.from_directory(tmp_path / "reference").provenance,
        al.twins.SimulatedTwin.from_directory(
            tmp_path / "simulated"
        ).twin.reference.provenance,
    ):
        assert provenance["versions"] == versions
        assert provenance["library_sources"] == {}
