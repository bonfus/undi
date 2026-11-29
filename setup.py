from setuptools import setup
import os
import shlex
import subprocess
import sys
import sysconfig
from glob import glob

use_blas = False

MKL_L = os.getenv("MKL_LIB", "-L/opt/intel/oneapi/mkl/latest/lib/intel64")
# For GNU:
MKL_L += " -lmkl_gf_lp64  -lmkl_gnu_thread -lmkl_core -D__MKL"
# For Intel:
# MKL_L += " -lmkl_intel_lp64  -lmkl_intel_thread -lmkl_core -D__MKL"
MKL_I = os.getenv("MKL_INCLUDE", "/opt/intel/oneapi/mkl/latest/include/")


def get_openmp_flags():
    """Get OpenMP compiler and linker flags"""
    if sys.platform == "darwin":
        # No OpenMP for the time being
        return {
            'compile': [],
            'link': [],
            'libraries': []
        }
        
    flags = {
        'compile': ['-fopenmp'],
        'link': ['-fopenmp'],
        'libraries': ['gomp']  # GNU OpenMP runtime
    }

    # Check compiler
    if os.environ.get('CC', 'gcc').endswith('clang'):
        flags['libraries'] = ['omp']  # Clang OpenMP runtime
    elif 'icpc' in os.environ.get('CXX', 'g++'):
        flags['compile'] = ['-qopenmp']
        flags['link'] = ['-qopenmp']

    return flags



# Pybind11
try:
    from pybind11.setup_helpers import build_ext, Pybind11Extension
    omp_flags = get_openmp_flags()

    ext_modules = [
        Pybind11Extension(
            "fast_quantum",
            ["undi/fast/permutations.cpp", "undi/fast/fast.cpp"],
            extra_compile_args='-O3 -ffast-math -g'.split() + omp_flags['compile'],
            extra_link_args='-O3 -ffast-math -g'.split() + omp_flags['link'],
            libraries=omp_flags['libraries'],
        ),
        Pybind11Extension(
            "fast_quantum_light",
            ["undi/fast/permutations.cpp", "undi/fast/fast_light.cpp"],
            extra_compile_args='-O3 -ffast-math -g'.split() + omp_flags['compile'],
            extra_link_args='-O3 -ffast-math -g'.split() + omp_flags['link'],
            libraries=omp_flags['libraries'],
        ),
    ]

    if use_blas:
        ext_modules += \
        [
            Pybind11Extension(
                "fast_quantum_blas",
                ["undi/fast/permutations.cpp", "undi/fast/fast_blas.cpp"],
                extra_compile_args='-O3 -ffast-math -g'.split() + omp_flags['compile'],
                extra_link_args='-O3 -ffast-math -g'.split() + omp_flags['link'] + MKL_L.split(),
                include_dirs=[MKL_I]
            ),
        ]

    ext_kwargs = {'ext_modules':ext_modules,
                  'headers': glob('undi/fast/*.hpp'),
                  'cmdclass' : {"build_ext": build_ext}
                 }
   

except ImportError:
    print("No Pybind11 => This is no good! Celio's algorithm will be very slow!")
    ext_kwargs = {}


setup(name='undi',
      version='1.1',
      description='Muon-Nuclear Dipolar Interaction',
      long_description=open('README.rst').read(),
      classifiers=['License :: OSI Approved :: GNU General Public License v3 or later (GPLv3+)',
                   'Programming Language :: Python :: 3 :: Only',
                   'Operating System :: OS Independent',
                   'Intended Audience :: Science/Research',
                   'Topic :: Scientific/Engineering :: Physics'],
      keywords='muSR spin nuclear',
      url='http://github.com/bonfus/undi',
      author='Pietro Bonfa',
      author_email='bonfus@gmail.com',
      license='GPLv3',
      packages=['undi', 'undi.fast', 'undi.kubo_toyabe'],
      include_package_data=True,
      requires = [
                  'setuptools',
                  'numpy',
                  'scipy'
                 ],
      extras_require = {
        'Fast C++ implementation':  ["pybind11"],
        'Progress bar':  ["tqdm"]
      },
      zip_safe=False,
      **ext_kwargs
    )
