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

"""Whether a saved result still answers the question its config asks."""

from pathlib import Path

def config_has_changed(config_path: Path, config_echo: str | None) -> bool:
    """Check if the current configuration file differs from what was recorded.
    
    Compared by content, not by mtime. The report carries the config it ran with
    in environment.config_echo. Mtimes are noise: editing a comment or merely
    writing the files in a particular order makes one newer than the other while
    nothing that decides a verdict has moved.
    
    Absence of evidence is not staleness: returns False if there is no config_echo
    to compare against or if the file cannot be read.
    """
    if config_echo is None:
        return False
    try:
        return config_path.read_text(encoding="utf-8") != config_echo
    except OSError:
        return False
