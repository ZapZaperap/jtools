from distutils.core import setup

setup(
    name="jtools",
    version="1.0",
    description="Personal tools for qutip and mathematics",
    author="Josias Langbehn",
    author_email="JLangbehn@zedat.fu-berlin.de",
    packages=["jtools"],
    install_requires=["numpy>=1.24", "scipy>=1.6", "matplotlib>=3.3.4", "sympy>=1.12", "qutip>=4.7.1", "h5py>=2.10"]
)
