from setuptools import setup
import os
from setuptools import dist

dist.Distribution().fetch_build_eggs(['Cython', 'numpy'])

import numpy
from Cython.Build import cythonize

# 依赖更新至最新稳定版（查询日期 2026-12-13）。
# 注：DSO 基线现由 single_asset/all_methods.py 的统一引擎实现，此 setup 为遗留保留。
required = [
    "pytest>=9.2.0",
    "cython>=3.3.2",
    "numpy>=2.4.6",
    "tensorflow>=2.22.0",
    "numba>=0.68.1",
    "sympy>=1.14.0",
    "pandas>=3.1.2",
    "scikit-learn>=1.10.0",
    "click>=8.3.0",
    "deap>=1.4.4",
    "pathos>=0.3.5",
    "seaborn>=0.13.2",
    "progress>=1.6.1",
    "tqdm>=4.70.1",
    "commentjson>=0.9.0",
    "PyYAML>=6.0.4",
    "prettytable>=3.19.0"
]

extras = {
    "control": [
        "mpi4py>=4.1.0",
        "gymnasium[box2d]>=1.4.0",
        "pybullet>=3.2.7",
        "stable-baselines3>=2.9.2"
    ],
    "regression": []
}
extras['all'] = list(set([item for group in extras.values() for item in group]))

setup(  name='dso',
        version='1.0dev',
        description='Deep symbolic optimization.',
        author='LLNL',
        packages=['dso'],
        setup_requires=["numpy", "Cython"],
        ext_modules=cythonize([os.path.join('dso','cyfunc.pyx')]), 
        include_dirs=[numpy.get_include()],
        install_requires=required,
        extras_require=extras
        )
