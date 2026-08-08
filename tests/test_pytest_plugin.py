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

"""The plugin must actually collect a study as a test, not just register a word."""

pytest_plugins = ["pytester"]


def test_marker_is_registered(pytestconfig) -> None:
    markers = pytestconfig.getini("markers")
    assert any(m.startswith("convergence(") for m in markers)


def test_marked_test_is_skipped_without_the_flag(pytester) -> None:
    """A study runs a solver, so it must be opt-in -- and say so when it opts out.

    Before this, the marker was registered and did nothing at all: a test marked
    @pytest.mark.convergence passed without running anything, which is the worst
    possible outcome for a verification suite.
    """
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.convergence(case="nonexistent/vvcase.yaml")
        def test_study():
            pass
        """
    )
    result = pytester.runpytest("-rs")
    result.assert_outcomes(skipped=1)
    result.stdout.fnmatch_lines(["*--vvkit-run*"])


def test_marked_test_without_a_case_is_a_usage_error(pytester) -> None:
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.convergence
        def test_study():
            pass
        """
    )
    result = pytester.runpytest("--vvkit-run")
    assert result.ret != 0
    result.stdout.fnmatch_lines(["*needs a case*"])


def test_fixture_is_available(pytester) -> None:
    """The fixture exists and is injectable, for tests that want the raw contract."""
    pytester.makepyfile(
        """
        def test_fixture(vvkit_study):
            assert callable(vvkit_study)
        """
    )
    result = pytester.runpytest()
    result.assert_outcomes(passed=1)
