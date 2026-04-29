from setuptools import setup, find_packages
from setuptools.command.build_ext import build_ext
from setuptools.extension import Extension
import os
import shlex
import subprocess
import torch


class CMakeExtension(Extension):
    def __init__(self, name, sourcedir=""):
        Extension.__init__(self, name, sources=[])
        self.sourcedir = os.path.abspath(sourcedir)


class CMakeBuild(build_ext):
    def run(self):
        for ext in self.extensions:
            self.build_extension(ext)

    def build_extension(self, ext):
        # Avoid compiling for all visible architectures when unset.
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")
        extdir = os.path.abspath(os.path.dirname(self.get_ext_fullpath(ext.name)))
        cmake_args = [
            f"-DCMAKE_PREFIX_PATH={torch.utils.cmake_prefix_path}",
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}",
            "-DBUILD_SHARED_LIBS=ON",
            "-GNinja",
        ]
        extra_cmake_args = os.environ.get("CMAKE_ARGS", "")
        if extra_cmake_args:
            cmake_args.extend(shlex.split(extra_cmake_args))

        build_temp = os.path.join(self.build_temp, ext.name)
        os.makedirs(build_temp, exist_ok=True)

        subprocess.check_call(["cmake", ext.sourcedir] + cmake_args, cwd=build_temp)
        subprocess.check_call(
            ["cmake", "--build", ".", "--target", ext.name], cwd=build_temp
        )


setup(
    name="freekv",
    packages=find_packages(),
    ext_modules=[CMakeExtension("freekv_cpp", "freekv_cpp")],
    cmdclass={"build_ext": CMakeBuild},
    zip_safe=False,
)
