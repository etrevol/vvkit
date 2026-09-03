# Copyright 2026 Artem Holovashchenko
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Athena++ specialized solver adapter plugin."""

import hashlib
import os
import re
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

import jinja2
import numpy as np

from vvkit.config import SolverConfig
from vvkit.runner.adapters import CaseSpec, SolverResult


class AthenaPlusPlusAdapter:
    """Specialized adapter for Athena++."""
    
    adapter_name = "Athena++"
    adapter_description = "Fully automated adapter for the Athena++ GRMHD AMR code (https://www.athena-astro.app/index.html)."
    
    adapter_help = """\
# Athena++ Plugin

This plugin provides a fully automated compilation and execution environment for the Athena++ astrophysical GRMHD AMR code.

## Plugin Arguments (`plugin_args`)
When configuring your `vvcase.yaml`, you can pass the following arguments under `solver.plugin_args`:

- `athena_source` *(string, optional)*: Path to the Athena++ source code. If provided, the plugin will compile Athena++ on-the-fly and cache the binary.
- `configure_args` *(list of strings, optional)*: List of arguments to pass to `configure.py` when compiling (e.g., `["--prob=shock_tube", "--coord=cylindrical", "--nscalars=1"]`).
- `executable` *(string, optional)*: Path to a pre-compiled Athena++ executable. Ignored if `athena_source` is provided. Default is `"athena"`.
- `output_stream` *(string, optional)*: The output stream block identifier to parse for fields (e.g., `"out1"`, `"out2"`). Default is `"out1"`.
- `use_wsl` *(boolean, optional)*: If `true`, compilation and execution are routed through Windows Subsystem for Linux natively.
- `wsl_distro` *(string, optional)*: The WSL distribution to use. Default is `"Ubuntu"`.

## Features
- Intelligently parses the output `.tab` files directly, automatically extracting coordinate bounds and field names. No need for a `reader` block in your `vvcase.yaml`!
- Caches compiled binaries using an MD5 hash of `configure_args` to avoid unnecessary rebuilds across multiple studies.
"""
    
    @classmethod
    def get_init_template(cls) -> str:
        return """version: 1
name: athena_shock_tube_example

solver:
  type: athena++
  template: athinput.sod.template
  plugin_args:
    athena_source: "/home/user/athena-collab"
    configure_args: ["--prob=shock_tube"]
    use_wsl: true
    wsl_distro: Ubuntu

mms:
  operator: "0"  # Shock tube doesn't strictly use MMS source terms
  solution: "0"
  symbols: {}
  domain: {x1: [-0.5, 0.5]}

study:
  type: spatial
  refinement:
    parameter: nx1
    values: [32, 64, 128, 256]
  reference: cell_average
  expected_order: 1.0
  order_tolerance: 0.2

report:
  formats: [html, json, junit]
  output_dir: reports/
"""

    def __init__(self, config: SolverConfig) -> None:
        self.config = config
        self.use_wsl = config.plugin_args.get("use_wsl", False)
        self.wsl_distro = config.plugin_args.get("wsl_distro", "Ubuntu")
        self.timeout_s = config.timeout_s
        self.template_path = Path(config.template) if config.template else None

        self.athena_source = self._expand(config.plugin_args.get("athena_source"))
        self._identity: dict[str, str] | None = None
        self.configure_args = config.plugin_args.get("configure_args", [])
        
        if self.athena_source:
            self.executable = self._build_athena()
        else:
            self.executable = self._expand(config.plugin_args.get("executable", "athena"))

    @staticmethod
    def _expand(value):
        """Expand ~ and ${VAR} in a path.

        A binary lives outside the study, so its location has to be written down, and an
        absolute path ties the config to one machine and one checkout. Moving studies
        between a worktree and the main tree otherwise means rewriting every config, in
        both directions, every time.

        With expansion a config can say ${ATHENA_ROOT}/bin/athena and stay correct
        wherever it is checked out. An unset variable is left as written rather than
        replaced by nothing, so the failure names the variable instead of reporting that
        "/bin/athena" could not be found.
        """
        if not value:
            return value
        return os.path.expandvars(os.path.expanduser(str(value)))

    def _build_athena(self) -> str:
        """Build Athena++ if source is provided and return the path to the executable."""
        import hashlib
        
        src_path = self.athena_source
        
        # Create a unique binary name based on the configure args
        args_str = " ".join(self.configure_args)
        args_hash = hashlib.md5(args_str.encode()).hexdigest()[:8]
        binary_name = f"athena_{args_hash}"
        
        # If binary already exists in the source bin/, use it
        if self.use_wsl:
            check_cmd = ["wsl", "-d", self.wsl_distro, "--", "bash", "-c", f"test -f {src_path}/bin/{binary_name}"]
            exists = subprocess.run(check_cmd, check=False).returncode == 0
        else:
            bin_path = Path(src_path).expanduser() / "bin" / binary_name
            exists = bin_path.exists()
            
        if not exists:
            allow_dirty = self.config.plugin_args.get("allow_dirty_build", False)
            src_path_fwd = str(src_path).replace("\\", "/")
            if not allow_dirty:
                git_status = self._shell(f"cd {shlex.quote(src_path_fwd)} && git status --porcelain 2>/dev/null").strip()
                if git_status:
                    raise RuntimeError(
                        f"Refusing to build Athena++ in {src_path} because it has uncommitted git changes.\n"
                        "Point athena_source at a dedicated tree, or set plugin_args.allow_dirty_build: true to build anyway."
                    )
                
                prob_req = None
                for i, arg in enumerate(self.configure_args):
                    if arg.startswith("--prob="):
                        prob_req = arg.split("=", 1)[1]
                        break
                    elif arg == "--prob" and i + 1 < len(self.configure_args):
                        prob_req = self.configure_args[i+1]
                        break
                
                if prob_req is not None:
                    build_state = self._shell(f"cat {shlex.quote(src_path_fwd)}/.build_state 2>/dev/null").strip()
                    if build_state:
                        prob_recorded = None
                        for line in build_state.splitlines():
                            if line.startswith("PROBLEM="):
                                prob_recorded = line.split("=", 1)[1].strip()
                                break
                        if prob_recorded and prob_recorded != prob_req:
                            raise RuntimeError(
                                f"Refusing to build Athena++ in {src_path} because its .build_state records "
                                f"PROBLEM={prob_recorded}, but the current config requests --prob={prob_req}.\n"
                                "Point athena_source at a dedicated tree, or set plugin_args.allow_dirty_build: true to build anyway."
                            )

            print(f"[vvkit] Compiling Athena++ from {src_path} with args: {args_str}")
            config_cmd = f"python3 configure.py {args_str}"
            make_cmd = f"make clean && make -j4 && cp bin/athena bin/{binary_name}"
            full_cmd = f"cd {src_path} && {config_cmd} && {make_cmd}"
            
            if self.use_wsl:
                build_cmd = ["wsl", "-d", self.wsl_distro, "--", "bash", "-c", full_cmd]
            else:
                build_cmd = ["bash", "-c", full_cmd]
                
            res = subprocess.run(build_cmd, check=False, capture_output=True, text=True, encoding='utf-8', errors='replace')
            if res.returncode != 0:
                print(res.stderr)
                raise RuntimeError(f"Failed to compile Athena++.\n{res.stderr}")
                
        return f"{src_path}/bin/{binary_name}"

    def run(self, case: CaseSpec, workdir: Path) -> SolverResult:
        # Create first, THEN resolve. Resolving a path that does not exist yet returns
        # the extended-length form on Windows -- \?\UNC\wsl.localhost\... for a
        # directory inside WSL -- and wsl.exe cannot translate that back to a Linux path,
        # so the solver starts in the wrong directory and cannot find its own input. The
        # symptom is a study that fails on its first run and succeeds on the second,
        # once the directory happens to exist.
        workdir.mkdir(parents=True, exist_ok=True)
        workdir = workdir.resolve()
        if self.config.plugin_args.get("clean_workdir", True):
            self._clear_stale_output(workdir)

        input_file_path = workdir / "solver.in"
        rendered = self.render_input(case)
        if rendered is not None:
            input_file_path.write_text(rendered, encoding="utf-8")

        # Prepare the command
        athena_cmd = f"{self.executable} -i solver.in"
        
        if self.use_wsl:
            cmd = ["wsl", "-d", self.wsl_distro, "--", "bash", "-c", athena_cmd]
        else:
            cmd = shlex.split(athena_cmd)

        stdout_file = workdir / "stdout.log"
        stderr_file = workdir / "stderr.log"

        start_time = time.perf_counter()
        with (
            stdout_file.open("w", encoding="utf-8") as out,
            stderr_file.open("w", encoding="utf-8") as err,
        ):
            proc = subprocess.run(
                cmd,
                cwd=workdir,
                stdout=out,
                stderr=err,
                timeout=self.timeout_s,
                check=False,
            )
        wall_time = time.perf_counter() - start_time

        fields: dict[str, Any] = {}
        coords: dict[str, Any] = {}

        if proc.returncode == 0:
            # Find the latest generated .tab file
            stream_pattern = self.config.plugin_args.get("output_stream", "out1")
            tab_files = list(workdir.glob(f"*.{stream_pattern}.*.tab"))
            if not tab_files:
                # Fallback to general search if the output_stream pattern doesn't match
                tab_files = list(workdir.glob("*.tab"))
                
            if not tab_files:
                raise FileNotFoundError(f"No .tab files found in {workdir} after Athena++ execution.")
            
            # Sort by name (e.g. Sod.block0.out1.00000.tab, Sod.block0.out1.00001.tab)
            # The last one is the final state
            tab_files.sort(key=lambda x: x.name)
            final_tab = tab_files[-1]

            coords, fields = self._parse_athena_tab(final_tab)

        meta: dict[str, Any] = dict(self.solver_identity())
        meta.update(self._parse_run_stats(stdout_file))
        if rendered is not None:
            meta["input_rendered"] = rendered

        return SolverResult(
            case_id=case.case_id,
            solution_fields=fields,
            coordinates=coords,
            wall_time=wall_time,
            exit_status=proc.returncode,
            stdout_path=stdout_file,
            stderr_path=stderr_file,
            history=self._parse_history(workdir),
            metadata=meta,
        )

    def _parse_athena_tab(self, filepath: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        """Parse Athena++ .tab file and extract coordinates and fields."""
        lines = filepath.read_text(encoding="utf-8").strip().splitlines()
        
        header = ""
        data_start_idx = 0
        for i, line in enumerate(lines):
            if line.startswith("# i"):
                header = line
            elif not line.startswith("#"):
                data_start_idx = i
                break
                
        if header.startswith("#"):
            header = header[1:].strip()
            
        columns = header.split()
        
        # Determine coordinates vs fields
        coord_names = [col for col in columns if col in ["x1v", "x2v", "x3v"]]
        # Standard variables
        field_names = [col for col in columns if col not in coord_names and col not in ["i", "j", "k"]]
        
        # Read the numerical data by flattening and reshaping
        all_floats = []
        for line in lines[data_start_idx:]:
            all_floats.extend([float(x) for x in line.split()])
        data = np.array(all_floats).reshape(-1, len(columns))
            
        coords: dict[str, Any] = {}
        fields: dict[str, Any] = {}
        
        coord_map = self.config.plugin_args.get("coords", {"x1v": "x", "x2v": "y", "x3v": "z"})
        field_map = self.config.plugin_args.get("fields", None)
        
        for idx, col in enumerate(columns):
            if col in coord_names:
                mapped_name = coord_map.get(col, col)
                coords[mapped_name] = data[:, idx]
            elif col in field_names:
                if field_map is not None:
                    if col in field_map:
                        fields[field_map[col]] = data[:, idx]
                else:
                    fields[col] = data[:, idx]
                
        return coords, fields

    #: Output a previous run may have left behind. Athena++ opens its history file in
    #: APPEND mode, and numbers .tab dumps sequentially, so a case directory that is
    #: reused silently mixes two runs together.
    STALE_PATTERNS = ("*.tab", "*.hst", "*.rst", "*.athdf", "*.athdf.xdmf", "*.vtk")

    def _clear_stale_output(self, workdir: Path) -> int:
        """Remove a previous run's output from a case directory.

        Not housekeeping: leaving it there corrupts results without any sign.

        Athena++ appends to its history file, so re-running a study into an existing
        workdir produces a .hst whose time column restarts partway down. Every
        time-series check then reads two runs as one. Measuring a torus this way gave a
        mass imbalance of -7.5e-5 on a rerun against -1.9e-5 on the first run of exactly
        the same case, with nothing to indicate which was real.

        The .tab dumps are worse, because they look fine. They are numbered in sequence
        and overwritten by name, so a shorter rerun leaves the longer previous run's
        final frames in place -- and this adapter reads the LAST frame it finds. The
        study would then compare a snapshot from a different run against the exact
        solution and report a confident order for it.
        """
        removed = 0
        for pattern in self.STALE_PATTERNS:
            for path in workdir.glob(pattern):
                path.unlink()
                removed += 1
        return removed

    def render_input(self, case: CaseSpec) -> str | None:
        """The input deck this case would be given, without running anything.

        Separate from run() so the same text can be fingerprinted for the cache and
        shown by `vv validate`.
        """
        if not (self.template_path and self.template_path.exists()):
            return None
        return jinja2.Template(
            self.template_path.read_text(encoding="utf-8")
        ).render(case=case, refinement_value=case.refinement_value,
                 params=case.user_params)

    def _shell(self, script: str, timeout: float = 60.0) -> str:
        """Run a short shell snippet where the executable lives, and return its stdout.

        Under ``use_wsl`` the binary is inside the distro, so a Windows-side stat or
        hash of it sees nothing at all. Everything that has to look at the binary goes
        through here so both modes give the same answer.
        """
        cmd = (["wsl", "-d", self.wsl_distro, "--", "bash", "-c", script]
               if self.use_wsl else ["bash", "-c", script])
        try:
            out = subprocess.run(
                cmd, capture_output=True, text=True, check=False, timeout=timeout,
                encoding="utf-8", errors="replace",
            )
        except (OSError, subprocess.SubprocessError):
            return ""
        return out.stdout if out.returncode == 0 else ""

    def solver_identity(self) -> dict[str, str]:
        """What produced the numbers, in the terms a reproduction attempt would need.

        The binary's own hash, the checkout it was built from, and the configure line
        recorded beside it. A study that reports an order of accuracy without saying
        which executable produced it cannot be reproduced, and reproducibility is the
        whole claim a verification report is making.
        
        If a generated MMS header exists in the source tree, its hash is included as
        mms_header_sha256. This is a best-effort correlation aid, not a guarantee that
        a prebuilt binary was actually compiled against this specific header file.
        """
        if self._identity is not None:
            return self._identity

        exe = str(self.executable)
        info: dict[str, str] = {"executable": exe}

        exe_fwd = exe.replace("\\", "/")
        out = self._shell(
            f"sha256sum {shlex.quote(exe_fwd)} 2>/dev/null | cut -d' ' -f1; "
            f"stat -c '%s:%Y' {shlex.quote(exe_fwd)} 2>/dev/null"
        )
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if len(lines) >= 1 and len(lines[0]) == 64:
            info["executable_sha256"] = lines[0]
        if len(lines) >= 2:
            info["executable_size_mtime"] = lines[1]

        # The source tree: whatever was named, else the checkout the binary sits in.
        # bin/athena_foo -> the directory holding configure.py.
        src = self.athena_source
        if not src:
            guess = str(Path(exe).parent.parent).replace("\\", "/")
            if self._shell(f"test -f {shlex.quote(guess)}/configure.py && echo yes"):
                src = guess
        if src:
            info["source_tree"] = str(src)
            src_fwd = str(src).replace("\\", "/")
            rev = self._shell(
                f"git -C {shlex.quote(src_fwd)} rev-parse --short HEAD 2>/dev/null"
            ).strip()
            if rev:
                dirty = self._shell(
                    f"git -C {shlex.quote(src_fwd)} status --porcelain 2>/dev/null | head -1"
                ).strip()
                info["source_rev"] = rev + ("-dirty" if dirty else "")
            state = self._shell(
                f"cat {shlex.quote(src_fwd)}/.build_state 2>/dev/null"
            ).strip()
            if state:
                info["build_state"] = state

            mms_header = f"{src_fwd}/src/pgen/mms_source_generated.hpp"
            mms_hash = self._shell(f"sha256sum {shlex.quote(mms_header)} 2>/dev/null | cut -d' ' -f1").strip()
            if mms_hash and len(mms_hash) == 64:
                info["mms_header_sha256"] = mms_hash

        self._identity = info
        return info

    @staticmethod
    def _parse_run_stats(stdout_path: Path) -> dict[str, float]:
        """Pull Athena++'s own end-of-run accounting out of its log.

        These are the only numbers that say what a case cost, and the cost of a
        verification ladder is what decides whether anyone will ever re-run it.
        """
        stats: dict[str, float] = {}
        try:
            text = stdout_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return stats
        tail = text[-4000:]
        patterns = {
            "cycles": r"cycle=(\d+)\s*$",
            "zone_cycles": r"zone-cycles\s*=\s*([0-9.eE+-]+)",
            "cpu_time_s": r"cpu time used\s*=\s*([0-9.eE+-]+)",
            "zone_cycles_per_sec": r"zone-cycles/cpu_second\s*=\s*([0-9.eE+-]+)",
        }
        for key, pat in patterns.items():
            m = re.findall(pat, tail, flags=re.MULTILINE)
            if m:
                try:
                    stats[key] = float(m[-1])
                except ValueError:
                    pass
        return stats

    def fingerprint(self, case: CaseSpec) -> str:
        """Everything that decides what this case computes.

        The rendered input and the binary. If both are unchanged, so is the answer, and
        re-running the solver would spend minutes reproducing bytes that are already on
        disk.
        """
        h = hashlib.sha256()
        h.update((self.render_input(case) or "").encode("utf-8"))
        ident = self.solver_identity()
        # Not Path.exists(): under use_wsl the binary is inside the distro and a
        # Windows-side stat returns nothing, so the binary dropped out of the
        # fingerprint entirely and a rebuilt solver kept serving cached results.
        h.update(ident.get("executable", "").encode("utf-8"))
        h.update(ident.get("executable_sha256", "").encode("utf-8"))
        h.update(ident.get("executable_size_mtime", "").encode("utf-8"))
        return h.hexdigest()

    def read_existing(self, case: CaseSpec, workdir: Path) -> SolverResult | None:
        """Re-read a completed run's output, without running the solver again."""
        workdir = Path(workdir)
        stream = self.config.plugin_args.get("output_stream", "out1")
        tab_files = (sorted(workdir.glob(f"*.{stream}.*.tab"))
                     or sorted(workdir.glob("*.tab")))
        if not tab_files:
            return None
        coords, fields = self._parse_athena_tab(tab_files[-1])
        # A re-read costs no wall time of its own, but the run it re-reads did: the
        # cycle counts and throughput are still in the log, and a cost table that goes
        # blank the moment the cache is used is a cost table nobody can rely on.
        meta: dict[str, Any] = dict(self.solver_identity())
        meta.update(self._parse_run_stats(workdir / "stdout.log"))
        meta["from_cache"] = True
        rendered_path = workdir / "solver.in"
        if rendered_path.exists():
            meta["input_rendered"] = rendered_path.read_text(
                encoding="utf-8", errors="replace"
            )
        return SolverResult(
            case_id=case.case_id,
            solution_fields=fields,
            coordinates=coords,
            wall_time=0.0,
            exit_status=0,
            stdout_path=workdir / "stdout.log",
            stderr_path=workdir / "stderr.log",
            history=self._parse_history(workdir),
            metadata=meta,
        )

    def _parse_history(self, workdir: Path) -> dict[str, np.ndarray]:
        """Parse Athena++ .hst history output into one array per column.

        A .tab dump is a snapshot, so it can show what a field looks like but never
        whether a budget closes: telling accretion from a boundary leak needs the inflow
        and outflow rates as functions of time, not their final values. The header is a
        single comment line of the form

            # [1]=time     [2]=dt       [3]=mass     [11]=disk_mass ...

        where the names past the built-ins are whatever the problem generator enrolled.
        """
        pattern = self.config.plugin_args.get("history_glob", "*.hst")
        paths = sorted(workdir.glob(pattern))
        if not paths:
            return {}
        path = paths[-1]

        names: list[str] = []
        rows: list[list[float]] = []
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("#"):
                    if "]=" in line and not names:
                        names = re.findall(r"\[\d+\]=(\S+)", line)
                    continue
                parts = line.split()
                if parts:
                    rows.append([float(v) for v in parts])

        if not names or not rows:
            return {}

        arr = np.array(rows, dtype=np.float64)
        if arr.shape[1] != len(names):
            # A column count disagreeing with the header means the file is being read
            # against the wrong generator. Say so rather than mis-label the columns.
            raise ValueError(
                f"{path.name}: the header names {len(names)} columns but the data has "
                f"{arr.shape[1]}. This history file does not match the problem generator."
            )
        return {name: arr[:, i] for i, name in enumerate(names)}
