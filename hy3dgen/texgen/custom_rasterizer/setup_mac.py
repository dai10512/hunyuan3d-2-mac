from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CppExtension

custom_rasterizer_module = CppExtension('custom_rasterizer_kernel', [
    'lib/custom_rasterizer_kernel/rasterizer.cpp',
    'lib/custom_rasterizer_kernel/grid_neighbor.cpp',
    'lib/custom_rasterizer_kernel/rasterizer_cpu_stub.cpp',
], extra_compile_args=['-O3', '-std=c++20', '-Wno-c++11-narrowing'])

setup(
    packages=find_packages(),
    version='0.1',
    name='custom_rasterizer',
    include_package_data=True,
    package_dir={'': '.'},
    ext_modules=[custom_rasterizer_module],
    cmdclass={'build_ext': BuildExtension},
)
