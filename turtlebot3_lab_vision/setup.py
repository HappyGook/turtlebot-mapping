import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'turtlebot3_lab_vision'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='nartrat',
    maintainer_email='arne.detlefsen@stu.haw-kiel.de',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'color_detector = turtlebot3_lab_vision.color_detector_node:main',
            'text_detector = turtlebot3_lab_vision.text_detector_node:main',
            'object_localizer = turtlebot3_lab_vision.object_localizer_node:main',
            'landmark_map_viewer = turtlebot3_lab_vision.landmark_map_viewer:main',
        ],
    },
)
