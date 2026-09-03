import os
import subprocess
import pytest
from pathlib import Path

from vvkit.config import SolverConfig
from vvkit.plugins.athena import AthenaPlusPlusAdapter

@pytest.fixture
def clean_git_repo(tmp_path):
    repo_dir = tmp_path / "athena_repo"
    repo_dir.mkdir()
    
    # Init git repo
    subprocess.run(["git", "init"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "test@test.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "core.filemode", "false"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "core.autocrlf", "false"], cwd=repo_dir, check=True)
    
    # Create initial commit
    dummy_file = repo_dir / "dummy.txt"
    dummy_file.write_text("hello")
    subprocess.run(["git", "add", "dummy.txt"], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-m", "Initial commit"], cwd=repo_dir, check=True)
    
    return repo_dir

def wsl_path(path):
    s = str(path)
    if ":" in s:
        drive, rest = s.split(":", 1)
        s = f"/mnt/{drive.lower()}{rest.replace(chr(92), '/')}"
    return s.replace("\\", "/")

def check_adapter_creation(repo_dir, configure_args=None, plugin_args=None, expected_error=None):
    if configure_args is None:
        configure_args = ["--prob=shock_tube"]
    
    args = {
        "athena_source": wsl_path(repo_dir),
        "configure_args": configure_args,
        "use_wsl": False,
    }
    if plugin_args:
        args.update(plugin_args)
        
    config = SolverConfig(
        type="athena++",
        template="dummy",
        plugin_args=args,
    )
    
    try:
        AthenaPlusPlusAdapter(config)
    except RuntimeError as e:
        msg = str(e)
        if expected_error:
            assert expected_error in msg, f"Expected '{expected_error}' in '{msg}'"
        else:
            # We expect compilation to fail, but NOT due to safety checks
            assert "Failed to compile Athena++" in msg, f"Unexpected error: {msg}"
    else:
        if expected_error:
            pytest.fail(f"Expected error containing '{expected_error}' but creation succeeded")

def test_uncommitted_changes_raises(clean_git_repo):
    # Dirty the tree
    dummy_file = clean_git_repo / "dummy.txt"
    dummy_file.write_text("modified")
    
    check_adapter_creation(
        clean_git_repo,
        expected_error="uncommitted git changes"
    )

def test_uncommitted_changes_bypassed_with_allow_dirty_build(clean_git_repo):
    # Dirty the tree
    dummy_file = clean_git_repo / "dummy.txt"
    dummy_file.write_text("modified")
    
    check_adapter_creation(
        clean_git_repo,
        plugin_args={"allow_dirty_build": True}
    )

def test_build_state_mismatch_raises(clean_git_repo):
    build_state = clean_git_repo / ".build_state"
    build_state.write_text("PROBLEM=different_problem\nHASH=123\n")
    subprocess.run(["git", "add", ".build_state"], cwd=clean_git_repo, check=True)
    subprocess.run(["git", "commit", "-m", "add build state"], cwd=clean_git_repo, check=True)
    
    check_adapter_creation(
        clean_git_repo,
        configure_args=["--prob=shock_tube"],
        expected_error=".build_state records PROBLEM=different_problem, but the current config requests --prob=shock_tube"
    )

def test_build_state_mismatch_bypassed_with_allow_dirty_build(clean_git_repo):
    build_state = clean_git_repo / ".build_state"
    build_state.write_text("PROBLEM=different_problem\nHASH=123\n")
    subprocess.run(["git", "add", ".build_state"], cwd=clean_git_repo, check=True)
    subprocess.run(["git", "commit", "-m", "add build state"], cwd=clean_git_repo, check=True)
    
    check_adapter_creation(
        clean_git_repo,
        configure_args=["--prob=shock_tube"],
        plugin_args={"allow_dirty_build": True}
    )

def test_no_build_state_does_not_raise(clean_git_repo):
    check_adapter_creation(
        clean_git_repo,
        configure_args=["--prob=shock_tube"]
    )

def test_not_a_git_repo_does_not_raise(tmp_path):
    not_repo = tmp_path / "not_repo"
    not_repo.mkdir()
    check_adapter_creation(
        not_repo,
        configure_args=["--prob=shock_tube"]
    )

def test_solver_identity_mms_header(clean_git_repo):
    bin_dir = clean_git_repo / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "athena"
    exe.write_text("binary")
    
    (clean_git_repo / "configure.py").write_text("mock")
    
    pgen_dir = clean_git_repo / "src" / "pgen"
    pgen_dir.mkdir(parents=True)
    mms_header = pgen_dir / "mms_source_generated.hpp"
    mms_header.write_text("content")
    
    config = SolverConfig(
        type="athena++",
        template="dummy",
        plugin_args={
            "executable": wsl_path(exe),
            "use_wsl": False,
        },
    )
    adapter = AthenaPlusPlusAdapter(config)
    ident = adapter.solver_identity()
    
    assert "mms_header_sha256" in ident
    
    import hashlib
    h = hashlib.sha256(b"content").hexdigest()
    assert ident["mms_header_sha256"] == h
    
    # Now remove it and check it is omitted
    mms_header.unlink()
    adapter._identity = None  # Clear cache
    ident_without = adapter.solver_identity()
    assert "mms_header_sha256" not in ident_without
