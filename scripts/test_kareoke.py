#!/usr/bin/env python3

import unittest
from pathlib import Path

import kareoke


class KareokePlatformTests(unittest.TestCase):
    def test_windows_uses_torch_cpu_instead_of_apple_mlx(self):
        backend, device = kareoke.choose_separator_backend(
            operating_system_name="Windows",
            machine_name="AMD64",
        )

        self.assertEqual(backend, "torch")
        self.assertEqual(device, "cpu")

    def test_apple_silicon_keeps_existing_mlx_backend(self):
        backend, device = kareoke.choose_separator_backend(
            operating_system_name="Darwin",
            machine_name="arm64",
        )

        self.assertEqual(backend, "mlx")
        self.assertEqual(device, "mps")

    def test_windows_separator_path_uses_scripts_directory(self):
        executable_path = kareoke.find_environment_executable(
            Path("C:/project/.venv"),
            "melband-roformer-infer",
            operating_system_name="nt",
        )

        self.assertEqual(
            executable_path.as_posix(),
            "C:/project/.venv/Scripts/melband-roformer-infer.exe",
        )


if __name__ == "__main__":
    unittest.main()
