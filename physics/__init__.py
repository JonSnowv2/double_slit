"""Business logic of the simulation. Uses only mathlib, never the GUI.

Modules:
    parameters: The validated settings of one experiment.
    wave_model: The wave side: brightness at each point of the screen.
    photons: The particle side: where single photons land.

Typical use:
    >>> from physics.parameters import SimulationParameters
    >>> from physics.wave_model import screen_positions, intensity_pattern
    >>> from physics.photons import PhotonSource
    >>> params = SimulationParameters(screen_points=11)
    >>> source = PhotonSource(screen_positions(params), intensity_pattern(params))
    >>> hit_x = source.fire()
"""
