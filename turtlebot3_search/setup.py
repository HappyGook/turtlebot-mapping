from glob import glob

from setuptools import find_packages
from setuptools import setup

package_name = 'turtlebot3_search'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=[]),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Oleg R.',
    maintainer_email='olegradzhabov@gmail.com',
    description='Wall-coverage search navigation on a known map (Nav2 goals only)',
    license='Apache License, Version 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'search_navigator = turtlebot3_search.search_navigator:main',
            'green_room_locator = turtlebot3_search.green_room_locator:main',
        ],
    },
)
