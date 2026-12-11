"""Tests for the validation gate script.

Tests the gate against synthetic fixtures:
- Crash (signal/exit code < 0)
- Timeout
- Missing report
- Changed failure identity at equal count
- Incomplete baseline
- Legitimate existing baseline failure
"""

import json
import os
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from verify_no_new_failures import (
    TestResult,
    compare_results,
    parse_junit_xml,
    save_artifacts,
    load_artifacts,
)


class TestValidationGate:
    """Test the validation gate logic with synthetic fixtures."""
    
    def test_crash_detection(self, tmp_path):
        """Gate must reject a crashed test run (signal/exit < 0)."""
        result = TestResult("abc123", tmp_path)
        result.exit_code = -11  # SIGSEGV
        result.crashed = True
        result.incomplete = True
        result.errors.append("Test suite crashed with signal 11")
        
        assert not result.is_valid
        assert result.crashed
        assert result.incomplete
    
    def test_timeout_detection(self, tmp_path):
        """Gate must reject a timed-out test run."""
        result = TestResult("abc123", tmp_path)
        result.exit_code = None
        result.timeout = True
        result.incomplete = True
        result.errors.append("Test suite timed out after 2400 seconds")
        
        assert not result.is_valid
        assert result.timeout
        assert result.incomplete
    
    def test_missing_report_detection(self, tmp_path):
        """Gate must reject a run with missing/incomplete JUnit report."""
        result = TestResult("abc123", tmp_path)
        result.exit_code = 0
        result.incomplete = True
        result.errors.append("JUnit XML report missing or not generated")
        
        assert not result.is_valid
        assert result.incomplete
    
    def test_collection_error_detection(self, tmp_path):
        """Gate must reject a run with collection errors."""
        result = TestResult("abc123", tmp_path)
        result.exit_code = 0
        result.incomplete = True
        result.errors.append("Test collection error detected")
        
        assert not result.is_valid
    
    def test_changed_failure_identity_at_equal_count(self, tmp_path):
        """Gate must reject when failure identity changes even if count is equal."""
        base_result = TestResult("base123", tmp_path / "base")
        base_result.exit_code = 1
        base_result.failure_ids = {"tests/test_foo.py::test_bar", "tests/test_foo.py::test_baz"}
        base_result.failed = 2
        
        head_result = TestResult("head123", tmp_path / "head")
        head_result.exit_code = 1
        # Same count, but different identity
        head_result.failure_ids = {"tests/test_foo.py::test_bar", "tests/test_foo.py::test_qux"}
        head_result.failed = 2
        
        passed, issues = compare_results(base_result, head_result)
        
        # Should fail because failure identity changed
        assert not passed
        assert len(issues) > 0
        assert "New failures introduced" in issues[0]
    
    def test_legitimate_baseline_failure(self, tmp_path):
        """Gate must accept when HEAD has same failures as baseline."""
        base_result = TestResult("base123", tmp_path / "base")
        base_result.exit_code = 1
        base_result.failure_ids = {"tests/test_foo.py::test_bar"}
        base_result.failed = 1
        
        head_result = TestResult("head123", tmp_path / "head")
        head_result.exit_code = 1
        # Same failure identity
        head_result.failure_ids = {"tests/test_foo.py::test_bar"}
        head_result.failed = 1
        
        passed, issues = compare_results(base_result, head_result)
        
        # Should pass: no new failures
        assert passed
        assert len(issues) == 0
    
    def test_fixed_failures_allowed(self, tmp_path):
        """Gate must accept when HEAD fixes some baseline failures."""
        base_result = TestResult("base123", tmp_path / "base")
        base_result.exit_code = 1
        base_result.failure_ids = {"tests/test_foo.py::test_bar", "tests/test_foo.py::test_baz"}
        base_result.failed = 2
        
        head_result = TestResult("head123", tmp_path / "head")
        head_result.exit_code = 1
        # Fewer failures (some fixed)
        head_result.failure_ids = {"tests/test_foo.py::test_bar"}
        head_result.failed = 1
        
        passed, issues = compare_results(base_result, head_result)
        
        # Should pass: no NEW failures, just fewer
        assert passed
        assert len(issues) == 0
    
    def test_incomplete_baseline_rejection(self, tmp_path):
        """Gate must reject if baseline is incomplete."""
        base_result = TestResult("base123", tmp_path / "base")
        base_result.exit_code = 0
        base_result.incomplete = True
        base_result.errors.append("Baseline incomplete")
        
        head_result = TestResult("head123", tmp_path / "head")
        head_result.exit_code = 0
        head_result.failure_ids = set()
        head_result.failed = 0
        
        passed, issues = compare_results(base_result, head_result)
        
        # Should fail: baseline invalid
        assert not passed
        assert any("Base run invalid" in issue for issue in issues)
    
    def test_save_and_load_artifacts(self, tmp_path):
        """Test artifact save/load round-trip."""
        result = TestResult("abc123", tmp_path)
        result.exit_code = 1
        result.duration = 123.45
        result.collected_tests = 100
        result.passed = 95
        result.failed = 3
        result.skipped = 2
        result.failure_ids = {"test1", "test2", "test3"}
        result.errors = ["error1"]
        
        # Save
        save_artifacts("abc123", result, tmp_path)
        
        # Load
        loaded = load_artifacts("abc123", tmp_path)
        
        assert loaded is not None
        assert loaded.commit_sha == "abc123"
        assert loaded.exit_code == 1
        assert loaded.duration == 123.45
        assert loaded.collected_tests == 100
        assert loaded.passed == 95
        assert loaded.failed == 3
        assert loaded.skipped == 2
        assert loaded.failure_ids == {"test1", "test2", "test3"}
        assert loaded.errors == ["error1"]
    
    def test_junit_xml_parsing(self, tmp_path):
        """Test JUnit XML parsing extracts failure IDs correctly."""
        junit_content = """<?xml version="1.0" encoding="UTF-8"?>
<testsuites>
  <testsuite name="pytest" errors="0" failures="2" skipped="0" tests="3" time="1.234">
    <testcase classname="tests.test_foo" name="test_bar" time="0.5">
      <failure message="AssertionError">Failed</failure>
    </testcase>
    <testcase classname="tests.test_foo" name="test_baz" time="0.6">
      <failure message="ValueError">Failed differently</failure>
    </testcase>
    <testcase classname="tests.test_foo" name="test_qux" time="0.134"/>
  </testsuite>
</testsuites>
"""
        junit_path = tmp_path / "junit.xml"
        junit_path.write_text(junit_content)
        
        result = TestResult("abc123", tmp_path)
        parse_junit_xml(junit_path, result)
        
        assert result.collected_tests == 3
        assert result.failed == 2
        assert len(result.failure_ids) == 2
        assert "tests.test_foo::test_bar" in result.failure_ids
        assert "tests.test_foo::test_baz" in result.failure_ids


class TestValidationGateIntegration:
    """Integration tests with actual subprocess calls (mocked)."""
    
    @patch("subprocess.run")
    def test_worktree_creation(self, mock_run, tmp_path):
        """Test that worktree creation calls git correctly."""
        from verify_no_new_failures import create_worktree
        
        mock_run.return_value = Mock(returncode=0, stdout="", stderr="")
        
        with patch("tempfile.mkdtemp") as mock_mkdtemp:
            mock_mkdtemp.return_value = str(tmp_path / "worktree")
            
            worktree = create_worktree("abc123", tmp_path)
            
            # Verify git worktree add was called
            mock_run.assert_called_once()
            call_args = mock_run.call_args[0][0]
            assert "git" in call_args[0]
            assert "worktree" in call_args[1]
            assert "add" in call_args[2]
    
    def test_exit_status_on_new_failure(self, tmp_path):
        """Gate's exit status must be non-zero on any new failure."""
        # This would be tested by running the actual script
        # Here we just verify the comparison logic
        base_result = TestResult("base123", tmp_path)
        base_result.exit_code = 0
        base_result.failure_ids = set()
        
        head_result = TestResult("head123", tmp_path)
        head_result.exit_code = 1
        head_result.failure_ids = {"test1"}
        
        passed, issues = compare_results(base_result, head_result)
        
        # Should fail: new failure introduced
        assert not passed
        assert len(issues) > 0