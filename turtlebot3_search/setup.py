from glob import glob

from setuptools import find_packages, setup

package_name = 'turtlebot3_search'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Oleg R.',
    maintainer_email='olegradzhabov@gmail.com',
    description='First milestone for visual search with TurtleBot3',
    license='Apache-2.0',
    url='https://github.com/HappyGook/turtlebot-mapping',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'visual_detector = turtlebot3_search.visual_detector:main',
            'search_planner = turtlebot3_search.search_planner:main',
            'search_coordinator = turtlebot3_search.search_coordinator:main',
        ],
    },
)
