#!/usr/bin/env python3
"""Validation gate: compare test failures between base and HEAD with exact identity matching.

This script runs full test suites on two commits (base and HEAD) in isolated worktrees with
private D-Bus/Xvfb sessions, then compares the exact failure identities (not just counts).

Requirements:
- Reject timeout, signal/crash, collection errors, missing/truncated results
- Compare exact failure node IDs, not "at most N failures"
- Preserve logs, pinned SHAs, counts, skips/deselections and duration outside tracked source
- Exit status fails on any new failure or incomplete run

Artifact verification mode (--verify-artifacts): revalidates complete structured results
against pinned commits without rerunning tests.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


class TestResult:
    """Structured test result from a pytest run."""
    
    def __init__(self, commit_sha: str, results_dir: Path):
        self.commit_sha = commit_sha
        self.results_dir = results_dir
        self.exit_code: Optional[int] = None
        self.duration: float = 0.0
        self.collected_tests: int = 0
        self.passed: int = 0
        self.failed: int = 0
        self.skipped: int = 0
        self.deselected: int = 0
        self.errors: List[str] = []
        self.failure_ids: Set[str] = set()
        self.incomplete = False
        self.timeout = False
        self.crashed = False
        self.log_path: Optional[Path] = None
    
    @property
    def is_valid(self) -> bool:
        """Check if the test run produced valid, complete results."""
        if self.exit_code is None:
            return False
        if self.timeout or self.crashed:
            return False
        if self.incomplete:
            return False
        return True
    
    def to_dict(self) -> Dict:
        return {
            "commit_sha": self.commit_sha,
            "exit_code": self.exit_code,
            "duration": self.duration,
            "collected_tests": self.collected_tests,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "deselected": self.deselected,
            "errors": self.errors,
            "failure_ids": sorted(self.failure_ids),
            "incomplete": self.incomplete,
            "timeout": self.timeout,
            "crashed": self.crashed,
            "valid": self.is_valid,
        }


def create_worktree(commit_sha: str, base_dir: Path) -> Path:
    """Create a temporary git worktree for testing a specific commit."""
    worktree_dir = Path(tempfile.mkdtemp(prefix=f"voxa-validation-{commit_sha[:8]}-"))
    
    result = subprocess.run(
        ["git", "worktree", "add", "--detach", str(worktree_dir), commit_sha],
        cwd=base_dir,
        capture_output=True,
        text=True,
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"Failed to create worktree for {commit_sha}: {result.stderr}")
    
    return worktree_dir


def cleanup_worktree(worktree_dir: Path, base_dir: Path) -> None:
    """Remove a temporary git worktree."""
    subprocess.run(
        ["git", "worktree", "remove", "--force", str(worktree_dir)],
        cwd=base_dir,
        capture_output=True,
    )
    if worktree_dir.exists():
        shutil.rmtree(worktree_dir, ignore_errors=True)


def run_test_suite(
    worktree_dir: Path,
    commit_sha: str,
    python_executable: str,
    results_dir: Path,
    timeout_seconds: int = 2400,
) -> TestResult:
    """Run the full test suite in a worktree with private D-Bus/Xvfb."""
    result = TestResult(commit_sha, results_dir)
    
    # Prepare results directory
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / f"{commit_sha[:8]}-pytest.log"
    junit_path = results_dir / f"{commit_sha[:8]}-junit.xml"
    
    result.log_path = log_path
    
    # Run pytest with JUnit XML output
    pytest_args = [
        python_executable,
        "-m", "pytest",
        "-q",
        "-p", "no:cacheprovider",
        f"--junit-xml={junit_path}",
        "--tb=short",
        "-v",
        "tests/",
    ]
    
    # Start in background with timeout
    start_time = time.time()
    
    try:
        # Use dbus-run-session and xvfb-run for isolation
        full_cmd = [
            "dbus-run-session",
            "--",
            "xvfb-run",
            "-a",
        ] + pytest_args
        
        with open(log_path, "w") as log_file:
            proc = subprocess.Popen(
                full_cmd,
                cwd=worktree_dir,
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
            
            try:
                proc.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                result.timeout = True
                result.incomplete = True
                result.errors.append(f"Test suite timed out after {timeout_seconds} seconds")
    except Exception as e:
        result.errors.append(f"Failed to run test suite: {e}")
        result.incomplete = True
        result.crashed = True
    
    result.duration = time.time() - start_time
    result.exit_code = proc.returncode if hasattr(proc, 'returncode') else None
    
    # Parse JUnit XML if it exists
    if junit_path.exists():
        parse_junit_xml(junit_path, result)
    else:
        result.incomplete = True
        result.errors.append("JUnit XML report missing or not generated")
    
    # Check for crash signals
    if result.exit_code is not None and result.exit_code < 0:
        result.crashed = True
        result.incomplete = True
        result.errors.append(f"Test suite crashed with signal {-result.exit_code}")
    
    return result


def parse_junit_xml(junit_path: Path, result: TestResult) -> None:
    """Parse JUnit XML report and extract test results."""
    try:
        import xml.etree.ElementTree as ET
        tree = ET.parse(junit_path)
        root = tree.getroot()
        
        # Handle both <testsuites> and <testsuite> roots
        if root.tag == "testsuites":
            # Find the first testsuite element
            testsuite = root.find(".//testsuite")
            if testsuite is None:
                raise ValueError("No <testsuite> found in <testsuites>")
        else:
            testsuite = root
        
        # Extract summary from testsuite element
        result.collected_tests = int(testsuite.get("tests", "0"))
        result.failed = int(testsuite.get("failures", "0"))
        result.skipped = int(testsuite.get("skipped", "0"))
        result.errors_list = int(testsuite.get("errors", "0"))
        
        # Extract failure IDs from testcases
        for testcase in testsuite.findall(".//testcase"):
            failure = testcase.find("failure")
            error = testcase.find("error")
            
            if failure is not None or error is not None:
                # Extract test name (classname + name)
                classname = testcase.get("classname", "")
                name = testcase.get("name", "")
                
                # Build node ID (pytest format)
                if classname:
                    node_id = f"{classname}::{name}"
                else:
                    node_id = name
                
                result.failure_ids.add(node_id)
        
        # Check for collection errors
        for testcase in testsuite.findall(".//testcase"):
            error = testcase.find("error")
            if error is not None and "collection" in error.get("message", "").lower():
                result.incomplete = True
                result.errors.append("Test collection error detected")
    except Exception as e:
        result.incomplete = True
        result.errors.append(f"Failed to parse JUnit XML: {e}")


def compare_results(base_result: TestResult, head_result: TestResult) -> Tuple[bool, List[str]]:
    """Compare base and HEAD test results with exact failure identity matching.
    
    Returns:
        (passed, issues): True if no new failures, list of issues found
    """
    issues = []
    
    # Check validity of both runs
    if not base_result.is_valid:
        issues.append(f"Base run invalid: {base_result.errors}")
    if not head_result.is_valid:
        issues.append(f"HEAD run invalid: {head_result.errors}")
    
    if issues:
        return False, issues
    
    # Check collection consistency
    if base_result.collected_tests != head_result.collected_tests:
        issues.append(
            f"Test collection mismatch: base={base_result.collected_tests}, head={head_result.collected_tests}"
        )
    
    # Compare failure identities (exact match, not just counts)
    new_failures = head_result.failure_ids - base_result.failure_ids
    fixed_failures = base_result.failure_ids - head_result.failure_ids
    
    if new_failures:
        issues.append(f"New failures introduced ({len(new_failures)}): {sorted(new_failures)[:10]}")
    
    # Note: We don't fail on fixed failures, only on new ones
    if not new_failures:
        # No new failures - check that existing failures match exactly
        if base_result.failure_ids != head_result.failure_ids:
            # This is okay if head has fewer failures (some were fixed)
            pass
    
    passed = len(issues) == 0
    return passed, issues


def save_artifacts(commit_sha: str, result: TestResult, artifacts_dir: Path) -> None:
    """Save test results to artifacts directory (outside tracked source)."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    
    # Save structured result
    result_path = artifacts_dir / f"{commit_sha[:8]}-result.json"
    with open(result_path, "w") as f:
        json.dump(result.to_dict(), f, indent=2)
    
    # Copy log if it exists
    if result.log_path and result.log_path.exists():
        log_dest = artifacts_dir / f"{commit_sha[:8]}-pytest.log"
        shutil.copy2(result.log_path, log_dest)


def load_artifacts(commit_sha: str, artifacts_dir: Path) -> Optional[TestResult]:
    """Load test results from artifacts directory."""
    result_path = artifacts_dir / f"{commit_sha[:8]}-result.json"
    
    if not result_path.exists():
        return None
    
    with open(result_path) as f:
        data = json.load(f)
    
    result = TestResult(commit_sha, artifacts_dir)
    result.exit_code = data.get("exit_code")
    result.duration = data.get("duration", 0.0)
    result.collected_tests = data.get("collected_tests", 0)
    result.passed = data.get("passed", 0)
    result.failed = data.get("failed", 0)
    result.skipped = data.get("skipped", 0)
    result.deselected = data.get("deselected", 0)
    result.errors = data.get("errors", [])
    result.failure_ids = set(data.get("failure_ids", []))
    result.incomplete = data.get("incomplete", False)
    result.timeout = data.get("timeout", False)
    result.crashed = data.get("crashed", False)
    
    return result


def verify_artifacts_mode(
    base_commit: str,
    head_commit: str,
    artifacts_dir: Path,
) -> int:
    """Verify mode: revalidate existing artifacts without rerunning tests."""
    base_result = load_artifacts(base_commit, artifacts_dir)
    head_result = load_artifacts(head_commit, artifacts_dir)
    
    if base_result is None:
        print(f"ERROR: No artifacts found for base commit {base_commit}")
        return 1
    
    if head_result is None:
        print(f"ERROR: No artifacts found for HEAD commit {head_commit}")
        return 1
    
    passed, issues = compare_results(base_result, head_result)
    
    if passed:
        print("✓ Artifact verification PASSED: no new failures")
        return 0
    else:
        print("✗ Artifact verification FAILED:")
        for issue in issues:
            print(f"  - {issue}")
        return 1


def run_full_comparison(
    base_commit: str,
    head_commit: str,
    python_executable: str,
    artifacts_dir: Path,
    timeout_per_suite: int = 2400,
) -> int:
    """Run full comparison: test both commits and compare results."""
    repo_root = Path.cwd()
    
    # Create worktrees
    print(f"Creating worktree for base: {base_commit[:8]}")
    base_worktree = create_worktree(base_commit, repo_root)
    
    print(f"Creating worktree for HEAD: {head_commit[:8]}")
    head_worktree = create_worktree(head_commit, repo_root)
    
    try:
        # Run base suite
        print(f"Running test suite on base ({base_commit[:8]})...")
        base_result = run_test_suite(
            base_worktree,
            base_commit,
            python_executable,
            artifacts_dir / "base",
            timeout_per_suite,
        )
        save_artifacts(base_commit, base_result, artifacts_dir / "base")
        
        # Run HEAD suite
        print(f"Running test suite on HEAD ({head_commit[:8]})...")
        head_result = run_test_suite(
            head_worktree,
            head_commit,
            python_executable,
            artifacts_dir / "head",
            timeout_per_suite,
        )
        save_artifacts(head_commit, head_result, artifacts_dir / "head")
        
        # Compare results
        print("Comparing results...")
        passed, issues = compare_results(base_result, head_result)
        
        if passed:
            print("✓ Validation PASSED: no new failures introduced")
            return 0
        else:
            print("✗ Validation FAILED:")
            for issue in issues:
                print(f"  - {issue}")
            return 1
            
    finally:
        # Cleanup worktrees
        cleanup_worktree(base_worktree, repo_root)
        cleanup_worktree(head_worktree, repo_root)


def main():
    parser = argparse.ArgumentParser(
        description="Validate test suite: compare failures between base and HEAD"
    )
    parser.add_argument(
        "--base",
        required=True,
        help="Base commit/branch to compare against (e.g., origin/strata/vxr2-voxa-ollama-follows-gpu-pref)"
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable to use for running tests"
    )
    parser.add_argument(
        "--verify-artifacts",
        metavar="DIR",
        help="Verify mode: revalidate existing artifacts in DIR without rerunning tests"
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=2400,
        help="Timeout per test suite in seconds (default: 2400)"
    )
    
    args = parser.parse_args()
    
    # Resolve commits
    base_sha_result = subprocess.run(
        ["git", "rev-parse", args.base],
        capture_output=True,
        text=True,
    )
    if base_sha_result.returncode != 0:
        print(f"ERROR: Cannot resolve base commit {args.base}")
        return 1
    
    base_commit = base_sha_result.stdout.strip()
    head_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    
    # Artifacts directory
    artifacts_dir = Path("/home/rhy/strata-fleet/out/vdemo05-validation")
    
    if args.verify_artifacts:
        # Verify mode
        return verify_artifacts_mode(base_commit, head_commit, Path(args.verify_artifacts))
    else:
        # Full comparison mode
        return run_full_comparison(
            base_commit,
            head_commit,
            args.python,
            artifacts_dir,
            args.timeout,
        )


if __name__ == "__main__":
    sys.exit(main())