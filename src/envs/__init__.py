import gymnasium

gymnasium.register(
    id="Dark-Key2Door-9x9-v0",
    entry_point="src.envs.dark_key_to_door:DarkKeyToDoor",
    max_episode_steps=50,
    kwargs={
        "size": 9
    }
)

gymnasium.register(
    id="Dark-Key2Door-3x3-v0",
    entry_point="src.envs.dark_key_to_door:DarkKeyToDoor",
    max_episode_steps=20,
    kwargs={
        "size": 3
    }
)

gymnasium.register(
    id="Q-Dark-Key2Door-9x9-v0",
    entry_point="src.envs.dark_key_to_door:QDarkKeyToDoor",
    max_episode_steps=50,
    kwargs={
        "size": 9
    }
)

gymnasium.register(
    id="Q-Dark-Key2Door-3x3-v0",
    entry_point="src.envs.dark_key_to_door:QDarkKeyToDoor",
    max_episode_steps=20,
    kwargs={
        "size": 3
    }
)

gymnasium.register(
    id="Q-Dark-Key2Door-13x13-v0",
    entry_point="src.envs.dark_key_to_door:QDarkKeyToDoor",
    max_episode_steps=100,
    kwargs={
        "size": 13
    }
)

gymnasium.register(
    id="Dark-Key2Door-13x13-v0",
    entry_point="src.envs.dark_key_to_door:DarkKeyToDoor",
    max_episode_steps=100,
    kwargs={
        "size": 13
    }
)

gymnasium.register(
    id="QDark-Room-9x9-v0",
    entry_point="src.envs.dark_room:QDarkRoom",
    max_episode_steps=20,
    kwargs={"size": 9, "terminate_on_goal": True},
)

gymnasium.register(
    id="Dark-Room-9x9-v0",
    entry_point="src.envs.dark_room:DarkRoom",
    max_episode_steps=20,
    kwargs={"size": 9, "terminate_on_goal": True},
)

gymnasium.register(
    id="QDark-Room-19x19-v0",
    entry_point="src.envs.dark_room:QDarkRoom",
    max_episode_steps=100,
    kwargs={"size": 19, "terminate_on_goal": True},
)

gymnasium.register(
    id="Dark-Room-19x19-v0",
    entry_point="src.envs.dark_room:DarkRoom",
    max_episode_steps=100,
    kwargs={"size": 19, "terminate_on_goal": True},
)

gymnasium.register(
    id="QStochastic-Dark-Room-9x9-v0",
    entry_point="src.envs.dark_room:QStochasticDarkRoom",
    max_episode_steps=30,
    kwargs={"size": 9, "terminate_on_goal": True, "eps": 0.25},
)

gymnasium.register(
    id="Stochastic-Dark-Room-9x9-v0",
    entry_point="src.envs.dark_room:StochasticDarkRoom",
    max_episode_steps=30,
    kwargs={"size": 9, "terminate_on_goal": True, "eps": 0.25},
)

gymnasium.register(
    id="GridWorld-5x5-v0",
    entry_point="src.envs.gridworld:GridWorld",
    kwargs={"size": 5, "num_steps": 15},
)


gymnasium.register(
    id="Semi-Circle-v0",
    entry_point="src.envs.semi_circle:PointEnv",
    max_episode_steps=20,  # from MetaDT
)


gymnasium.register(
    id="Semi-Circle-Sparse-v0",
    entry_point="src.envs.semi_circle:SparsePointEnv",
    max_episode_steps=60,  # from VariBAD
    kwargs={
        "goal_radius": 0.2
    }
)

gymnasium.register(
    'HalfCheetahVel-v0',
    entry_point='src.envs.half_cheetah_vel:HalfCheetahVelEnv',
    max_episode_steps=200,
    kwargs={},
)

gymnasium.register(
    'AntDir-v0',
    entry_point='src.envs.ant_dir:AntDirEnv',
    max_episode_steps=200,
    kwargs={},
)

gymnasium.register(
    id="QJanus-9x9-v0",
    entry_point="src.envs.janus:QJanus",
    max_episode_steps=20,
    kwargs={"size": 9, "terminate_on_goal": True},
)

gymnasium.register(
    id="Janus-9x9-v0",
    entry_point="src.envs.janus:Janus",
    max_episode_steps=20,
    kwargs={"size": 9, "terminate_on_goal": True},
)


gymnasium.register(
    id="QJanus-19x19-v0",
    entry_point="src.envs.janus:QJanus",
    max_episode_steps=100,
    kwargs={"size": 19, "terminate_on_goal": True},
)

gymnasium.register(
    id="QJanus-Dual-19x19-v0",
    entry_point="src.envs.janus:QJanusDual",
    max_episode_steps=100,
    kwargs={"size": 19, "terminate_on_goal": True},
)

gymnasium.register(
    id="Janus-19x19-v0",
    entry_point="src.envs.janus:Janus",
    max_episode_steps=100,
    kwargs={"size": 19, "terminate_on_goal": True},
)

gymnasium.register(
    id="Janus-Default-19x19-v0",
    entry_point="src.envs.janus:Janus",
    max_episode_steps=100,
    kwargs={"size": 19, "terminate_on_goal": True, "dynamic_type": "default"},
)

gymnasium.register(
    id="Janus-Inverted-19x19-v0",
    entry_point="src.envs.janus:Janus",
    max_episode_steps=100,
    kwargs={"size": 19, "terminate_on_goal": True, "dynamic_type": "inverted"},
)

gymnasium.register(
        'HopperParams-v0',
        entry_point='src.envs.hopper_params:HopperParamsEnv',
        max_episode_steps=200,
        kwargs={},
)

gymnasium.register(
        'Walker2dParams-v0',
        entry_point='src.envs.walker_params:Walker2dParamsEnv',
        max_episode_steps=200,
        kwargs={},
    )
