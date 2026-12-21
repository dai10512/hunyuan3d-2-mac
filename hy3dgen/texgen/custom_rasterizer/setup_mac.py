# Added by dai10512 (2026), adapted from setup.py: CPU-only build of custom_rasterizer for macOS.
# Licensed under the Tencent Hunyuan 3D 2.0 Community License (see LICENSE).
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CppExtension

custom_rasterizer_module = CppExtension('custom_rasterizer_kernel', [
    'lib/custom_rasterizer_kernel/rasterizer.cpp',
    'lib/custom_rasterizer_kernel/grid_neighbor.cpp',
    'lib/custom_rasterizer_kernel/rasterizer_cpu_stub.cpp',
], define_macros=[('CR_CPU_ONLY', None)], extra_compile_args=['-O3', '-std=c++20', '-Wno-c++11-narrowing'])

setup(
    packages=find_packages(),
    version='0.1',
    name='custom_rasterizer',
    include_package_data=True,
    package_dir={'': '.'},
    ext_modules=[custom_rasterizer_module],
    cmdclass={'build_ext': BuildExtension},
)
