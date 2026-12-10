# Modified for this distribution: reduced OOD environment set or registration stub.
# Original Minimax attribution and Apache-2.0 license are retained.
"""
Copyright (c) Meta Platforms, Inc. and affiliates.
All rights reserved.

This source code is licensed under the license found in the
LICENSE file in the root directory of this source tree.
"""

from typing import Tuple, Optional

import jax
import jax.numpy as jnp
from flax import struct
import chex

from .common import (
	DIR_TO_VEC,
	make_maze_map,
)
from .maze import (
	Maze,
	EnvParams,
	EnvState
)

# Local subset: four maze families used by the OOD benchmark.

class FourRooms(Maze):
	def __init__(
		self,
		height=17,
		width=17,
		agent_view_size=5,
		see_through_walls=True,
		see_agent=False,
		normalize_obs=False,
		max_episode_steps=250,
		singleton_seed=-1):

		super().__init__(
			height=height,
			width=width,
			agent_view_size=agent_view_size,
			see_through_walls=see_through_walls,
			see_agent=see_agent,
			normalize_obs=normalize_obs,
			max_episode_steps=max_episode_steps,
			singleton_seed=singleton_seed
		)

		assert height % 2 == 1 and width % 2 == 1, \
			'Grid height and width must be odd'

		wall_map = jnp.zeros((height, width), dtype=jnp.bool_)
		wall_map = wall_map.at[height//2, :].set(True)
		wall_map = wall_map.at[:, width//2].set(True)
		self.wall_map = wall_map

		self.room_h = height//2
		self.room_w = width//2

		self.all_pos_idxs = jnp.arange(height*width)
		self.goal_pos_mask = (~wall_map).flatten()
		self.agent_pos_mask = self.goal_pos_mask

	def reset_env(
		self,
		key: chex.PRNGKey
	) -> Tuple[chex.Array, EnvState]:
		# Randomize door positions
		params = self.params

		key, x_rng, y_rng = jax.random.split(key,3)
		x_door_idxs = jax.random.randint(x_rng, (2,), 0, self.room_w) \
			+ jnp.array([0, self.room_w+1], dtype=jnp.uint32)

		y_door_idxs = jax.random.randint(y_rng, (2,), 0, self.room_h) \
			+ jnp.array([0, self.room_h+1], dtype=jnp.uint32)

		wall_map = self.wall_map.at[self.room_h, x_door_idxs].set(False)
		wall_map = wall_map.at[y_door_idxs,self.room_w].set(False)

		# Randomize goal pos
		key, subkey = jax.random.split(key)
		goal_pos_idx = jax.random.choice(subkey, self.all_pos_idxs, shape=(), p=self.goal_pos_mask)
		goal_pos = jnp.array([goal_pos_idx%params.width, goal_pos_idx//params.width], dtype=jnp.uint32)

		# Randomize agent pos
		key, subkey = jax.random.split(key)
		agent_pos_mask = self.agent_pos_mask.at[goal_pos_idx].set(False)
		agent_pos_idx = jax.random.choice(subkey, self.all_pos_idxs, shape=(), p=self.agent_pos_mask)
		agent_pos = jnp.array([agent_pos_idx%params.width, agent_pos_idx//params.width], dtype=jnp.uint32)

		key, subkey = jax.random.split(key)
		agent_dir_idx = jax.random.choice(subkey, 4)

		maze_map = make_maze_map(
			self.params,
			wall_map,
			goal_pos,
			agent_pos,
			agent_dir_idx,
			pad_obs=True)

		state = EnvState(
			agent_pos=agent_pos,
			agent_dir=DIR_TO_VEC[agent_dir_idx],
			agent_dir_idx=agent_dir_idx,
			goal_pos=goal_pos,
			wall_map=wall_map,
			maze_map=maze_map,
			time=0,
			terminal=False,
		)

		return self.get_obs(state), state

class Crossing(Maze):
	def __init__(
		self,
		height=9,
		width=9,
		n_crossings=5,
		agent_view_size=5,
		see_through_walls=True,
		see_agent=False,
		normalize_obs=False,
		max_episode_steps=250,
		singleton_seed=-1):
		self.n_crossings = n_crossings
		max_episode_steps = 4*(height+2)*(width+2)

		super().__init__(
			height=height,
			width=width,
			agent_view_size=agent_view_size,
			see_through_walls=see_through_walls,
			see_agent=see_agent,
			normalize_obs=normalize_obs,
			max_episode_steps=max_episode_steps,
			singleton_seed=singleton_seed
		)

	def reset_env(
		self,
		key: chex.PRNGKey
	) -> Tuple[chex.Array, EnvState]:
		params = self.params
		height, width = params.height, params.width
		goal_pos = jnp.array([width-1, height-1])
		agent_pos = jnp.array([0,0], dtype=jnp.uint32)
		agent_dir_idx = 0

		# Generate walls
		wall_map = jnp.zeros((height, width), dtype=jnp.bool_)

		row_y_choices = jnp.arange(1,height-1,2)
		col_x_choices = jnp.arange(1,width-1,2)

		rng, subrng = jax.random.split(key)
		dirs = jax.random.permutation(
			subrng,
			jnp.concatenate(
				(jnp.zeros(len(row_y_choices)),
				 jnp.ones(len(col_x_choices)))
			)
		)[:self.n_crossings]

		n_v = sum(dirs.astype(jnp.uint32))
		n_h = len(dirs) - n_v

		rng, row_rng, col_rng = jax.random.split(rng, 3)

		row_ys_mask = jax.random.permutation(row_rng, (jnp.arange(len(row_y_choices)) < n_v).repeat(2))
		if height % 2 == 0:
			row_ys_mask = jnp.concatenate((row_ys_mask, jnp.zeros(2)))
		else:
			row_ys_mask = jnp.concatenate((row_ys_mask, jnp.zeros(1)))

		row_ys_mask = jnp.logical_and(
			jnp.zeros(height, dtype=jnp.bool_).at[row_y_choices].set(True),
			row_ys_mask
		)

		col_xs_mask = jax.random.permutation(col_rng, (jnp.arange(len(col_x_choices)) < n_h).repeat(2))
		if width % 2 == 0:
			col_xs_mask = jnp.concatenate((col_xs_mask, jnp.zeros(2)))
		else:
			col_xs_mask = jnp.concatenate((col_xs_mask, jnp.zeros(1)))

		col_xs_mask = jnp.logical_and(
			jnp.zeros(width, dtype=jnp.bool_).at[col_x_choices].set(True),
			col_xs_mask
		)

		wall_map = jnp.logical_or(
			wall_map,
			jnp.tile(jnp.expand_dims(row_ys_mask,-1), (1,width))
		)

		wall_map = jnp.logical_or(
			wall_map,
			jnp.tile(jnp.expand_dims(col_xs_mask,0), (height,1))
		)

		# Generate wall openings
		def _scan_step(carry, rng):
			wall_map, pos, passed_wall, last_dir, last_dir_idx = carry

			dir_idx = jax.random.randint(rng,(),0,2)

			go_dir = (~passed_wall)*DIR_TO_VEC[dir_idx] + passed_wall*last_dir
			next_pos = pos + go_dir

			# If next pos is the right border, force direction to be down
			collide = jnp.logical_or(
				(next_pos[0] >= width),
				(next_pos[1] >= height)
			)
			go_dir = collide*DIR_TO_VEC[(dir_idx+1)%2] + (~collide)*go_dir
			dir_idx = (dir_idx+1)%2 + (~collide)*dir_idx

			next_pos = collide*(pos + go_dir) + (~collide)*next_pos

			last_dir = go_dir
			last_dir_idx = dir_idx
			pos = next_pos

			passed_wall = wall_map[pos[1],pos[0]]
			wall_map = wall_map.at[pos[1], pos[0]].set(False)

			return (wall_map, pos.astype(jnp.uint32), passed_wall, last_dir, last_dir_idx), None

		n_steps_to_goal = width + height - 2
		rng, *subrngs = jax.random.split(rng, n_steps_to_goal+1)

		pos = agent_pos
		passed_wall = jnp.array(False)
		last_dir = DIR_TO_VEC[0]

		(wall_map, pos, passed_wall, last_dir, last_dir_idx), _ = jax.lax.scan(
			_scan_step,
			(wall_map, pos, passed_wall, last_dir, 0),
			jnp.array(subrngs),
			length=n_steps_to_goal
		)

		maze_map = make_maze_map(
			self.params,
			wall_map,
			goal_pos,
			agent_pos,
			agent_dir_idx,
			pad_obs=True)

		state = EnvState(
			agent_pos=agent_pos,
			agent_dir=DIR_TO_VEC[agent_dir_idx],
			agent_dir_idx=agent_dir_idx,
			goal_pos=goal_pos,
			wall_map=wall_map,
			maze_map=maze_map,
			time=0,
			terminal=False,
		)

		return self.get_obs(state), state

NEIGHBOR_WALL_OFFSETS = jnp.array([
	[1,0], # right
	[0,1], # bottom
	[-1,0], # left
	[0,-1], # top
	[0,0] # self
], dtype=jnp.int32)

class PerfectMaze(Maze):
	def __init__(
		self,
		height=13,
		width=13,
		agent_view_size=5,
		see_through_walls=True,
		see_agent=False,
		normalize_obs=False,
		max_episode_steps=250,
		singleton_seed=-1):

		assert height % 2 == 1 and width % 2 == 1, \
			'Maze dimensions must be odd.'

		max_episode_steps = 2*(width+2)*(height+2)
		super().__init__(
			height=height,
			width=width,
			agent_view_size=agent_view_size,
			see_through_walls=see_through_walls,
			see_agent=see_agent,
			normalize_obs=normalize_obs,
			max_episode_steps=max_episode_steps,
			singleton_seed=singleton_seed
		)

	def reset_env(
		self,
		key: chex.PRNGKey
	) -> Tuple[chex.Array, EnvState]:
		"""
		Generate a perfect maze using an iterated search procedure.
		"""
		params = self.params
		height, width = self.params.height, self.params.width
		n_tiles = height*width

		# Track maze wall map
		wall_map = jnp.ones((height, width), dtype=jnp.bool_)

		# Track visited, walkable tiles
		_h = height//2+1
		_w = width//2+1
		visited_map = jnp.zeros((_h, _w), dtype=jnp.bool_)
		vstack = jnp.zeros((_h*_w, 2), dtype=jnp.uint32)
		vstack_size = 0

		# Get initial start tile in walkable index
		key, subkey = jax.random.split(key)
		start_pos_x = jax.random.randint(subkey, (), 0, _w)
		start_pos_y = jax.random.randint(subkey, (), 0, _h)
		start_pos = jnp.array([start_pos_x,start_pos_y], dtype=jnp.uint32)

		# Set initial start tile as visited
		visited_map = visited_map.at[
			start_pos[1],start_pos[0]
		].set(True)
		wall_map = wall_map.at[
			2*start_pos[1],2*start_pos[0]
		].set(False)
		vstack = vstack.at[vstack_size:vstack_size+2].set(start_pos)
		vstack_size += 2

		def _scan_step(carry, key):
			# Choose last visited tile and move to a neighbor
			wall_map, visited_map, vstack, vstack_size = carry

			abs_pos = 2*vstack[vstack_size-1]

			neighbor_wall_offsets = NEIGHBOR_WALL_OFFSETS.at[-1].set(
				vstack[vstack_size-2] - vstack[vstack_size-1]
			)

			# Find a random unvisited neighbor
			neighbor_pos = \
				jnp.minimum(
					jnp.maximum(
						jnp.tile(abs_pos, (len(NEIGHBOR_WALL_OFFSETS),1)) \
						+ 2*neighbor_wall_offsets, 0
					),
					jnp.array([width, height], dtype=jnp.uint32)
				)

			# Check for unvisited neighbors. Set self to unvisited if all visited.
			neighbor_visited = visited_map.at[
				neighbor_pos[:,1]//2, neighbor_pos[:,0]//2
			].get()

			n_neighbor_visited = neighbor_visited[:4].sum()
			all_visited = n_neighbor_visited == 4
			all_visited_post = n_neighbor_visited >= 3
			neighbor_visited = neighbor_visited.at[-1].set(~all_visited)

			# Choose a random unvisited neigbor and remove walls between current tile
			# and this neighbor and at this neighbor.
			rand_neighbor_idx = jax.random.choice(
				key, jnp.arange(len(NEIGHBOR_WALL_OFFSETS)), p=~neighbor_visited)
			rand_neighbor_pos = neighbor_pos[rand_neighbor_idx]
			rand_neighbor_wall_pos = abs_pos + (~all_visited)*neighbor_wall_offsets[rand_neighbor_idx]
			remove_wall_pos = jnp.concatenate(
				(jnp.expand_dims(rand_neighbor_pos, 0),
				 jnp.expand_dims(rand_neighbor_wall_pos,0)), 0)
			wall_map = wall_map.at[
				remove_wall_pos[:,1], remove_wall_pos[:,0]
			].set(False)

			# Set selected neighbor as visited
			visited_map = visited_map.at[
				rand_neighbor_pos[1]//2,rand_neighbor_pos[0]//2
			].set(True)

			# Pop current tile from stack if all neighbors have been visited
			vstack_size -= all_visited_post

			# Push selected neighbor onto stack
			vstack = vstack.at[vstack_size].set(
				rand_neighbor_pos//2
			)
			vstack_size += ~all_visited

			return (wall_map, visited_map, vstack, vstack_size), None

		# for i in range(3*_h*_w):
		max_n_steps = 2*_w*_h
		key, *subkeys = jax.random.split(key, max_n_steps+1)
		(wall_map, visited_map, vstack, vstack_size), _ = jax.lax.scan(
			_scan_step,
			(wall_map, visited_map, vstack, vstack_size),
			jnp.array(subkeys),
			length=max_n_steps
		)

		# Randomize goal position
		all_pos_idx = jnp.arange(height*width)

		key, subkey = jax.random.split(key)
		goal_mask = ~wall_map.flatten()
		goal_pos_idx = jax.random.choice(subkey, all_pos_idx, p=goal_mask)
		goal_pos = jnp.array([goal_pos_idx%width, goal_pos_idx//width])

		# Randomize agent position
		key, subkey = jax.random.split(key)
		agent_mask = goal_mask.at[goal_pos_idx].set(False)
		agent_pos_idx = jax.random.choice(subkey, all_pos_idx, p=agent_mask)
		agent_pos = jnp.array([agent_pos_idx%width, agent_pos_idx//width], dtype=jnp.uint32)

		# Randomize agent dir
		key, subkey = jax.random.split(key)
		agent_dir_idx = jax.random.choice(subkey, 4)

		maze_map = make_maze_map(
			self.params,
			wall_map,
			goal_pos,
			agent_pos,
			agent_dir_idx,
			pad_obs=True)

		state = EnvState(
			agent_pos=agent_pos,
			agent_dir=DIR_TO_VEC[agent_dir_idx],
			agent_dir_idx=agent_dir_idx,
			goal_pos=goal_pos,
			wall_map=wall_map,
			maze_map=maze_map,
			time=0,
			terminal=False,
		)

		return self.get_obs(state), state

class PerfectMazeMedium(PerfectMaze):
	def __init__(self, *args, **kwargs):
		super().__init__(height=19, width=19, *args, **kwargs)
