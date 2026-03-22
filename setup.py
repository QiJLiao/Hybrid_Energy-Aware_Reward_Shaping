from setuptools import setup, find_packages

setup(
    name="hears",
    version="1.0.0",
    description="Hybrid Energy-Aware Reward Shaping (H-EARS) for Physics-Guided Policy Optimization",
    author="Qijun Liao, Jue Yang, Yiting Kang, Xinxin Zhao, Yong Zhang, Mingan Zhao",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.23",
        "torch>=1.13",
        "gymnasium>=0.29",
        "tensorboard>=2.11",
    ],
    extras_require={
        "mujoco": ["mujoco>=3.0", "gymnasium[mujoco]>=0.29"],
        "mpc":    ["osqp>=0.6", "scipy>=1.10"],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
    ],
)
