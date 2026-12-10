# JaxUED maze components

This package contains a subset of JaxUED 0.0.2 by Samuel Coward, licensed under Apache-2.0 (see LICENSE).
Source: https://github.com/dramacow/jaxued, revision 0f8f1284677375b889e4f13a32c9617cd009f8c4.

The included modules provide Maze dynamics, solvability checks, level representation and prefabs, random level generation, the recurrent ResetRNN module and automatic replay of the current level. Unused environments, rendering, level mutation, replay samplers and reset wrappers are omitted; package exports have been reduced accordingly. The Maze dynamics and retained generator are unchanged. JaxUED is imported locally from vendor/ rather than installed from an external research repository. The original component license and attribution apply.

At the stated revision, upstream pyproject.toml explicitly declares Apache-2.0. The revision does not include a standalone LICENSE file; the Apache-2.0 text is supplied locally. The retained maze/level.py matches the upstream source SHA-256 ce0326e8dadbef8a9be3570e6700fcc0dfedd6cabd8ab83131748af54e594401.
