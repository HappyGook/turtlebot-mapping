from glob import glob

from setuptools import setup

package_name = 'turtlebot3_mapdiff'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Oleg R.',
    maintainer_email='olegradzhabov@gmail.com',
    description='Highlights changes between an old map and the live Cartographer map',
    license='MIT',
    entry_points={
        'console_scripts': [
            'map_diff = turtlebot3_mapdiff.map_diff:main',
        ],
    },
)
