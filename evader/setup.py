# Used by catkin_python_setup() in CMakeLists.txt. Do not run directly.
from setuptools import setup
from catkin_pkg.python_setup import generate_distutils_setup

setup(**generate_distutils_setup(
    packages=["evader"],
    package_dir={"": "src"},
))
