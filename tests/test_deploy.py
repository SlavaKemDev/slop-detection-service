"""Exercise deployment state with real Git and stubbed containers/models."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "deploy/deploy.sh"


class DeployTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.origin = self.root / "origin.git"
        self.repo = self.root / "non-slop"
        self.git("init", "--bare", "--initial-branch=main", str(self.origin))
        self.git("clone", str(self.origin), str(self.repo))
        self.git("config", "user.email", "deploy-test@example.invalid", cwd=self.repo)
        self.git("config", "user.name", "Deploy test", cwd=self.repo)
        (self.repo / "deploy").mkdir()
        shutil.copyfile(SCRIPT, self.repo / "deploy/deploy.sh")
        (self.repo / ".gitignore").write_text(".env\nmodels/\n")
        (self.repo / "version").write_text("initial\n")
        self.git("add", ".", cwd=self.repo)
        self.git("commit", "-m", "Initial deployment", cwd=self.repo)
        self.git("push", "-u", "origin", "main", cwd=self.repo)
        self.initial = self.git("rev-parse", "HEAD", cwd=self.repo)
        (self.repo / ".env").write_text("BOT_TOKEN=test-placeholder\n")
        (self.repo / "models").mkdir()
        (self.repo / "models/A.pth").write_bytes(b"model-placeholder")
        self.state = self.root / "home/.local/state/non-slop"
        self.state.mkdir(parents=True)
        self.marker = self.state / "deployed-commit"
        self.marker.write_text(self.initial + "\n")
        self.events = self.root / "events"
        self.fail = self.root / "fail-up"
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        self.executable(bin_dir / "flock", "#!/bin/sh\nexit 0\n")
        self.executable(bin_dir / "python3", """#!/bin/sh
printf 'prepare %s %s\\n' "$(git rev-parse HEAD)" "$(umask)" >> "$TEST_EVENTS"
""")
        self.executable(bin_dir / "sudo", """#!/bin/sh
test "$1" = -n && test "$2" = docker || exit 2
revision=$(git rev-parse HEAD)
printf 'docker %s %s\\n' "$revision" "$*" >> "$TEST_EVENTS"
case " $* " in
    *" up "*)
        if test -e "$TEST_FAIL" && { test "$revision" = "$TEST_TARGET" || test "${TEST_FAIL_ALL:-0}" = 1; }; then
            exit 1
        fi
        ;;
esac
""")
        self.env = dict(os.environ, HOME=str(self.root / "home"),
                        PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
                        TEST_EVENTS=str(self.events), TEST_FAIL=str(self.fail), TEST_TARGET="")

    def git(self, *args, cwd=None):
        result = subprocess.run(["git", *args], cwd=cwd, check=True, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return result.stdout.strip()

    @staticmethod
    def executable(path, content):
        path.write_text(content)
        path.chmod(0o755)

    def advance_remote(self):
        writer = self.root / "writer"
        self.git("clone", str(self.origin), str(writer))
        self.git("config", "user.email", "deploy-test@example.invalid", cwd=writer)
        self.git("config", "user.name", "Deploy test", cwd=writer)
        (writer / "version").write_text("updated\n")
        (writer / "new-module.py").write_text("pass\n")
        self.git("add", "new-module.py", cwd=writer)
        self.git("commit", "-am", "Update main", cwd=writer)
        self.git("push", "origin", "main", cwd=writer)
        return self.git("rev-parse", "HEAD", cwd=writer)

    def deploy(self):
        return subprocess.run(["bash", str(self.repo / "deploy/deploy.sh")], env=self.env,
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def assert_preserved(self):
        self.assertEqual(self.git("branch", "--show-current", cwd=self.repo), "main")
        self.assertEqual((self.repo / ".env").read_text(), "BOT_TOKEN=test-placeholder\n")
        self.assertEqual((self.repo / "models/A.pth").read_bytes(), b"model-placeholder")
        self.assertEqual(self.git("status", "--porcelain", cwd=self.repo), "")

    def test_unchanged_successful_commit_skips_build(self):
        result = self.deploy()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.events.exists())
        self.assert_preserved()

    def test_changed_main_records_only_successful_deployment(self):
        target = self.advance_remote()
        result = self.deploy()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.marker.read_text().strip(), target)
        self.assertEqual(self.git("rev-parse", "HEAD", cwd=self.repo), target)
        self.assertEqual((self.repo / "new-module.py").stat().st_mode & 0o777, 0o644)
        events = self.events.read_text()
        self.assertIn("prepare " + target + " 0022", events)
        self.assertIn("--profile telegram build", events)
        self.assertIn("up --detach --wait --wait-timeout 240", events)
        self.assert_preserved()

    def test_failed_deployment_rolls_back_and_retries_updated_head(self):
        target = self.advance_remote()
        self.env["TEST_TARGET"] = target
        self.fail.touch()
        result = self.deploy()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.marker.read_text().strip(), self.initial)
        self.assertEqual(self.git("rev-parse", "HEAD", cwd=self.repo), target)
        self.assert_preserved()
        self.fail.unlink()
        result = self.deploy()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.marker.read_text().strip(), target)
        attempts = [line.split()[1] for line in self.events.read_text().splitlines()
                    if line.startswith("docker ") and " up " in line]
        self.assertEqual(attempts, [target, self.initial, target])
        self.assert_preserved()

    def test_failed_rollback_still_returns_to_main(self):
        target = self.advance_remote()
        self.env.update(TEST_TARGET=target, TEST_FAIL_ALL="1")
        self.fail.touch()
        result = self.deploy()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Rollback failed", result.stderr)
        self.assertEqual(self.marker.read_text().strip(), self.initial)
        self.assertEqual(self.git("rev-parse", "HEAD", cwd=self.repo), target)
        self.assert_preserved()


if __name__ == "__main__":
    unittest.main()
