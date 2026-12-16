from setuptools import setup

setup(
    name='glucoenv',
    version='0.1.0',
    packages=['glucoenv', 'glucoenv.env', 'glucoenv.agent', 'glucoenv.visualiser'],
    install_requires=[
            'PyYAML==6.0.1',
            'pandas==2.2.1',
            'numpy==1.26.3',
            'matplotlib==3.8.3',
            'torch==2.2.0+cu118',
            'torchaudio==2.2.0+cu118',
            'torchvision==0.17.0+cu118',
            'torchdiffeq==0.2.3',
            'torchcubicspline @ git+https://github.com/patrick-kidger/torchcubicspline.git@d16c6bf5b63d03dbf2977c70e19a320653b5e4a8',
        ],
    url='capsml.com',
    license='MIT License',
    author='Chirath Hettiarachchi',
    author_email='chirathyh@gmail.com',
    description='Glucose Control Environment'
)
