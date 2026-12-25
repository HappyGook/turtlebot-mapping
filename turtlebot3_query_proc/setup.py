from setuptools import find_packages, setup

package_name = 'turtlebot3_query_proc'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools', 'openai', 'ollama', 'httpx', 'PyYAML'],
    zip_safe=True,
    maintainer='root',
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
            'question_answer_node = '
            'turtlebot3_query_proc.question_answer_node:main',
        ],
    },
)
