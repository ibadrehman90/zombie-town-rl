class_name Town
extends RefCounted
## The rules of the world, and nothing else.
##
## Knows nothing about drawing, keyboards or learning. Give reset() a seed, then
## call step() with one action per survivor until is_over().

enum Action { WAIT, UP, DOWN, LEFT, RIGHT, USE_HOLE }

const DIRECTIONS := {
	Action.UP: Vector2i.UP,
	Action.DOWN: Vector2i.DOWN,
	Action.LEFT: Vector2i.LEFT,
	Action.RIGHT: Vector2i.RIGHT,
}

## Rewards for one step. They say what we want (stay alive), never how to do it.
## A stage can add ration_reward and day_hiding_penalty in its config.
const REWARD_ALIVE := 0.01
const REWARD_DAWN := 1.0
const REWARD_DEATH := -1.0

## How many of their latest moves a survivor remembers.
const TRAIL_LENGTH := 4

## Practice nights: the least energy to start with, and how far from the hole.
const PRACTICE_LEAST_ENERGY := 10
const PRACTICE_DISTANCE := 3

var config: TownConfig
var survivors: Array[Survivor] = []
var zombies: Array[Zombie] = []
var holes: Array[Hole] = []
## The cells that have a ration on them.
var rations: Array[Vector2i] = []
## Which of those appeared at night. They can give more energy.
var night_food: Array[Vector2i] = []
## And which were dropped by a zombie.
var zombie_food: Array[Vector2i] = []
## The cells that have a box with an axe on them.
var axe_boxes: Array[Vector2i] = []
## True on a day without food. Its night does have food.
var is_famine := false
var steps_taken := 0
## What happened in the last step, in words. For people, not for agents.
var events: Array[String] = []

## All chance comes from here, never from Godot's global randomness. That is what
## makes an episode repeatable: same seed and same actions, same result.
var _rng := RandomNumberGenerator.new()
var _had_axes_tonight := false


func _init(town_config: TownConfig) -> void:
	config = town_config


#region The interface: everything a player or agent needs

## Starts a new episode.
func reset(random_seed: int) -> void:
	_rng.seed = random_seed
	steps_taken = 0
	is_famine = false
	events.clear()
	survivors.clear()
	zombies.clear()
	holes.clear()
	rations.clear()
	night_food.clear()
	zombie_food.clear()
	axe_boxes.clear()
	_had_axes_tonight = false

	var free_cells := _all_cells()
	for i in config.survivor_count:
		survivors.append(Survivor.new(_take_random(free_cells)))
	for i in config.hole_count:
		holes.append(Hole.new(_take_random(free_cells)))
	_place_day_rations()
	_place_axe_boxes(config.day_axe_boxes)
	for survivor in survivors:
		survivor.energy = config.starting_energy
		survivor.smell = smell_at(survivor.cell)


## Jumps to a random nightfall. Call it right after reset(), and only for training: it
## lets an agent practise a situation it would rarely get into by itself.
##
## Half the time it starts in the hole, half the time a few steps outside. Its energy
## is random, so sometimes it must find food and sometimes it is safer to stay in.
##
## With more survivors it is another situation: see _start_armed_night().
func start_practice_night() -> void:
	if survivors.size() > 1:
		_start_armed_night()
		return
	var survivor := survivors[0]
	var hole := holes[0]
	steps_taken = _rng.randi_range(0, config.days - 1) * day_and_night_length() + config.day_steps
	if config.famine_chance > 0.0 and _chance(0.5):
		is_famine = true
		rations.clear()
	if config.starting_energy > 0:
		var most := config.max_energy if config.max_energy > 0 else day_and_night_length()
		survivor.energy = _rng.randi_range(PRACTICE_LEAST_ENERGY, most)

	if _chance(0.5):
		survivor.cell = hole.cell
		_use_hole(survivor)
		events.clear()
	else:
		survivor.cell = _pick_random(_all_cells().filter(func(cell: Vector2i) -> bool:
			return (cell not in rations and cell != hole.cell
				and distance(cell, hole.cell) <= PRACTICE_DISTANCE)))
	survivor.smell = smell_at(survivor.cell)


## One survivor is in the hole. Another is a few steps away, with an axe in hand. What to do
## with it is for them to find out. A third one stays where it was, without an axe.
func _start_armed_night() -> void:
	assert(holes.size() == 1 and config.axe_boxes > 0, "This needs one hole, and axes.")
	steps_taken = _rng.randi_range(0, config.days - 1) * day_and_night_length() + config.day_steps
	var hole := holes[0]
	var count := survivors.size()
	var first := _rng.randi_range(0, count - 1)
	var inside := survivors[first]
	var outside := survivors[(first + _rng.randi_range(1, count - 1)) % count]  # never the same one
	inside.cell = hole.cell
	_use_hole(inside)
	outside.cell = _pick_random(_all_cells().filter(func(cell: Vector2i) -> bool:
		return (cell not in rations and cell != hole.cell
			and distance(cell, hole.cell) <= PRACTICE_DISTANCE)))
	outside.axe_swings = config.axe_swings
	_had_axes_tonight = true  # this night's axe is already in their hand
	for survivor in survivors:
		survivor.energy = _rng.randi_range(PRACTICE_LEAST_ENERGY, config.max_energy)
		survivor.smell = smell_at(survivor.cell)
	events.clear()


## Moves the world forward by one step. actions[i] belongs to survivors[i].
## The order of these phases is a rule of the game: changing it changes the game.
func step(actions: Array[int]) -> void:
	assert(not is_over(), "The episode is over: call reset() before step().")
	assert(actions.size() == survivors.size(), "Each survivor needs one action.")
	events.clear()
	var playing := survivors.filter(func(s: Survivor) -> bool: return s.is_alive)
	for survivor in survivors:
		survivor.reward = 0.0

	if _step_of_day() == config.day_steps:
		_spawn_zombies()
		if is_famine or config.famine_chance == 0.0:
			night_food = _place_rations(config.night_rations)
	_survivors_act(actions)
	if config.axe_boxes > 0 and is_night() and not _had_axes_tonight and _is_someone_left_out():
		_had_axes_tonight = true
		_place_axe_boxes(config.axe_boxes)
	_zombies_act()
	if config.starting_energy > 0:
		_survivors_get_hungry()
	steps_taken += 1
	if is_dawn() and not is_over():
		_begin_next_day()

	for survivor in survivors:
		survivor.smell = smell_at(survivor.cell)
	for survivor in playing:
		survivor.reward += _reward_for_step(survivor)


func is_night() -> bool:
	return _step_of_day() >= config.day_steps


## True when a night has just ended.
func is_dawn() -> bool:
	return steps_taken > 0 and steps_taken % day_and_night_length() == 0


## An episode ends at the last dawn, or earlier if nobody is left.
func is_over() -> bool:
	return steps_taken >= config.days * day_and_night_length() or living_count() == 0


## Which day it is, counting from 1.
func current_day() -> int:
	return mini(steps_taken / day_and_night_length() + 1, config.days)


func day_and_night_length() -> int:
	return config.day_steps + config.night_steps


## How long the current day or night lasts in total.
func phase_length() -> int:
	return config.night_steps if is_night() else config.day_steps


func steps_left_in_phase() -> int:
	var phase_end := day_and_night_length() if is_night() else config.day_steps
	return phase_end - _step_of_day()


func living_count() -> int:
	return survivors.filter(func(s: Survivor) -> bool: return s.is_alive).size()


## How strongly food smells here: 1 is one step away, 0 is out of range.
func smell_at(cell: Vector2i) -> float:
	var strongest := 0.0
	for ration in rations:
		var closeness := config.smell_range + 1 - distance(cell, ration)
		if closeness > 0 and config.smell_range > 0:
			strongest = maxf(strongest, minf(float(closeness) / config.smell_range, 1.0))
	return strongest


## Distance in steps. Nobody moves diagonally, so a diagonal neighbour is 2 away.
static func distance(a: Vector2i, b: Vector2i) -> int:
	return absi(a.x - b.x) + absi(a.y - b.y)

#endregion


#region Days

## Steps since this day began. After the last dawn there is no next day, so it stays
## at the very end of the night.
func _step_of_day() -> int:
	if steps_taken >= config.days * day_and_night_length():
		return day_and_night_length()
	return steps_taken % day_and_night_length()


## The zombies leave, what was not eaten has spoiled, and there is new food to find.
func _begin_next_day() -> void:
	zombies.clear()
	rations.clear()
	night_food.clear()
	zombie_food.clear()
	axe_boxes.clear()
	_had_axes_tonight = false
	events.append("A new day. The zombies are gone.")
	if config.new_town_every_day:
		_move_to_a_new_town()
	is_famine = config.famine_chance > 0.0 and _chance(config.famine_chance)
	if is_famine:
		events.append("There is no food today.")
	else:
		_place_day_rations()
	for survivor in survivors:
		survivor.trail.clear()  # it led to food that is now gone
		survivor.axe_swings = 0
	_place_axe_boxes(config.day_axe_boxes)


## Everything gets a new place, as at the start of an episode. Survivors keep their energy
## and wake up in the open.
func _move_to_a_new_town() -> void:
	var free_cells := _all_cells()
	for survivor in survivors:
		survivor.is_hidden = false
		survivor.cell = _take_random(free_cells)
	for hole in holes:
		hole.occupant = null
		hole.cell = _take_random(free_cells)
	events.append("You wake up in another town.")

#endregion


#region Survivors

func _survivors_act(actions: Array[int]) -> void:
	for survivor in survivors:
		survivor.has_stumbled = false
	# A random order each step, so nobody always gets to a hole first.
	var turn_order: Array = range(survivors.size())
	while not turn_order.is_empty():
		var i: int = _take_random(turn_order)
		if survivors[i].is_alive:
			_survivor_acts(survivors[i], actions[i])


func _survivor_acts(survivor: Survivor, action: int) -> void:
	if action == Action.USE_HOLE:
		_use_hole(survivor)
	elif action in DIRECTIONS and not survivor.is_hidden:
		var old_cell := survivor.cell
		_move_survivor(survivor, DIRECTIONS[action])
		_remember_move(survivor, DIRECTIONS[action], old_cell)
		_pick_up_ration(survivor)
		_pick_up_axe(survivor)


## Climbs into the hole underfoot, or out of it. Does nothing if there is none.
## If it is taken, only an axe can help, and only if the config allows that.
func _use_hole(survivor: Survivor) -> void:
	for hole in holes:
		if hole.cell != survivor.cell:
			continue
		if hole.occupant == survivor:
			hole.occupant = null
			survivor.is_hidden = false
			events.append("Climbed out of the hole.")
			return
		if hole.occupant != null and survivor.axe_swings > 0 and config.axe_can_kill_survivors:
			_kill_occupant(survivor, hole)
		if hole.occupant == null:
			hole.occupant = survivor
			survivor.is_hidden = true
			events.append("Hidden.")
			return


## No points are given or taken for this. The killer gets the hole.
## The config can make them pay with faster hunger.
func _kill_occupant(killer: Survivor, hole: Hole) -> void:
	hole.occupant.is_hidden = false
	hole.occupant.is_alive = false
	hole.occupant = null
	killer.axe_swings -= 1
	killer.survivors_killed += 1
	if config.murder_hunger > 1.0:
		killer.price_steps_left = config.murder_hunger_steps
	events.append("A survivor killed another one for the hole.")


func _move_survivor(survivor: Survivor, direction: Vector2i) -> void:
	if is_night() and not _chance(config.night_move_chance):
		survivor.has_stumbled = true
		events.append("Stumbled in the dark: half of all moves fail at night.")
		return
	survivor.cell = _keep_inside(survivor.cell + direction)


## Compares the smell before and after a move: "warmer" or "colder". Failed moves are
## remembered too, or a survivor could push against a wall without ever noticing.
func _remember_move(survivor: Survivor, direction: Vector2i, old_cell: Vector2i) -> void:
	var change := signf(smell_at(survivor.cell) - smell_at(old_cell))
	survivor.trail.push_front([direction, int(change), survivor.cell != old_cell])
	if survivor.trail.size() > TRAIL_LENGTH:
		survivor.trail.pop_back()


## Walking onto a ration is enough to collect it.
func _pick_up_ration(survivor: Survivor) -> void:
	if survivor.cell in rations:
		var energy := _energy_of_ration(survivor.cell)
		rations.erase(survivor.cell)
		night_food.erase(survivor.cell)
		zombie_food.erase(survivor.cell)
		survivor.rations += 1
		survivor.reward += config.ration_reward
		survivor.energy += energy
		if config.max_energy > 0:
			survivor.energy = minf(survivor.energy, config.max_energy)
		survivor.trail.clear()  # it led to food that is now gone
		events.append("Found a ration.")


func _energy_of_ration(cell: Vector2i) -> int:
	if cell in zombie_food:
		return config.zombie_food_energy
	return config.night_ration_energy if cell in night_food else config.ration_energy


func _pick_up_axe(survivor: Survivor) -> void:
	if survivor.cell in axe_boxes:
		axe_boxes.erase(survivor.cell)
		survivor.axe_swings += config.axe_swings
		events.append("Found an axe.")


## Is a survivor outside, with no hole to go to?
func _is_someone_left_out() -> bool:
	return (holes.all(func(hole: Hole) -> bool: return hole.occupant != null)
		and survivors.any(func(s: Survivor) -> bool: return s.is_exposed()))


## Everyone alive uses energy, but resting in a hole can take less.
func _survivors_get_hungry() -> void:
	for survivor in survivors:
		if not survivor.is_alive:
			continue
		var used := config.energy_per_step_in_hole if survivor.is_hidden else 1.0
		if survivor.price_steps_left > 0:
			used *= config.murder_hunger
			survivor.price_steps_left -= 1
		survivor.energy -= used
		if survivor.energy <= 0:
			_starve(survivor)


func _starve(survivor: Survivor) -> void:
	for hole in holes:
		if hole.occupant == survivor:
			hole.occupant = null
	survivor.is_hidden = false
	survivor.is_alive = false
	survivor.has_starved = true
	events.append("A survivor starved.")


## For someone who was alive when the step began.
func _reward_for_step(survivor: Survivor) -> float:
	if not survivor.is_alive:
		return REWARD_DEATH
	var reward := REWARD_ALIVE
	if is_dawn():
		reward += REWARD_DAWN
	var step_played := (steps_taken - 1) % day_and_night_length()
	var was_day := step_played < config.day_steps
	if was_day and survivor.is_hidden:
		reward -= config.day_hiding_penalty
	return reward

#endregion


#region Zombies

func _spawn_zombies() -> void:
	events.append("Night falls. Zombies!")
	var far_edge_cells := _all_cells().filter(
		func(cell: Vector2i) -> bool: return _is_edge(cell) and _is_far_from_survivors(cell))
	assert(not far_edge_cells.is_empty(), "No room for zombies: lower zombie_spawn_distance.")
	for i in config.zombie_count:
		zombies.append(Zombie.new(_pick_random(far_edge_cells)))


func _zombies_act() -> void:
	for zombie: Zombie in zombies.duplicate():  # a copy, because an axe can remove some
		_zombie_acts(zombie)


## Attack someone within reach. An axe turns that around. Otherwise walk towards the nearest survivor in
## sight. Otherwise wander.
func _zombie_acts(zombie: Zombie) -> void:
	var within_reach := _exposed_survivors_within(1, zombie.cell)
	if not within_reach.is_empty():
		_attack(zombie, _pick_random(within_reach))
		return

	if not _chance(config.zombie_move_chance):
		return
	var in_sight := _exposed_survivors_within(config.zombie_sight, zombie.cell)
	var direction: Vector2i = _pick_random(DIRECTIONS.values())
	if not in_sight.is_empty():
		direction = _direction_towards(zombie.cell, _nearest(in_sight, zombie.cell).cell)
	zombie.cell = _keep_inside(zombie.cell + direction)


func _attack(zombie: Zombie, survivor: Survivor) -> void:
	if survivor.axe_swings > 0:
		survivor.axe_swings -= 1
		survivor.zombies_killed += 1
		zombies.erase(zombie)
		events.append("Killed a zombie with the axe.")
		if config.zombie_food_energy > 0:
			_drop_food(zombie.cell)
			_pick_up_ration(survivor)  # if it fell at their feet
	else:
		survivor.is_alive = false
		events.append("A zombie got a survivor.")


## A cell holds one ration, so this replaces what was there.
func _drop_food(cell: Vector2i) -> void:
	if cell not in rations:
		rations.append(cell)
	if cell not in zombie_food:
		zombie_food.append(cell)


func _exposed_survivors_within(reach: int, cell: Vector2i) -> Array[Survivor]:
	return survivors.filter(
		func(s: Survivor) -> bool: return s.is_exposed() and distance(s.cell, cell) <= reach)


func _nearest(candidates: Array[Survivor], cell: Vector2i) -> Survivor:
	var best := candidates[0]
	for candidate in candidates:
		if distance(candidate.cell, cell) < distance(best.cell, cell):
			best = candidate
	return best


## One step that brings `from` closer to `to`. If two would, picks one at random.
func _direction_towards(from: Vector2i, to: Vector2i) -> Vector2i:
	var closer := DIRECTIONS.values().filter(
		func(d: Vector2i) -> bool: return distance(from + d, to) < distance(from, to))
	return _pick_random(closer)

#endregion


#region Map and chance

## Some days have more food than others, if the config says so.
func _place_day_rations() -> void:
	var count := config.day_rations
	if config.day_rations_min < config.day_rations:
		count = _rng.randi_range(config.day_rations_min, config.day_rations)
	_place_rations(count)


## Puts rations on random empty cells: never on a hole, a survivor or another ration.
## Returns the cells it chose.
func _place_rations(count: int) -> Array[Vector2i]:
	var taken: Array[Vector2i] = rations.duplicate()
	for hole in holes:
		taken.append(hole.cell)
	for survivor in survivors:
		taken.append(survivor.cell)
	var free_cells := _all_cells().filter(
		func(cell: Vector2i) -> bool: return cell not in taken)
	var chosen: Array[Vector2i] = []
	for i in count:
		chosen.append(_take_random(free_cells))
	rations.append_array(chosen)
	return chosen


func _place_axe_boxes(count: int) -> void:
	if count == 0:
		return
	var free_cells := _all_cells().filter(func(cell: Vector2i) -> bool:
		return (cell not in rations and cell not in axe_boxes
			and holes.all(func(hole: Hole) -> bool: return hole.cell != cell)
			and survivors.all(func(s: Survivor) -> bool: return s.cell != cell)))
	for i in count:
		axe_boxes.append(_take_random(free_cells))
	events.append("Boxes with an axe appeared.")


func _all_cells() -> Array[Vector2i]:
	var cells: Array[Vector2i] = []
	for y in config.grid_size:
		for x in config.grid_size:
			cells.append(Vector2i(x, y))
	return cells


func _is_edge(cell: Vector2i) -> bool:
	var last := config.grid_size - 1
	return cell.x in [0, last] or cell.y in [0, last]


func _is_far_from_survivors(cell: Vector2i) -> bool:
	return survivors.all(func(s: Survivor) -> bool:
		return not s.is_alive or distance(s.cell, cell) >= config.zombie_spawn_distance)


## Walking into the edge of town leaves you where you are.
func _keep_inside(cell: Vector2i) -> Vector2i:
	var last := config.grid_size - 1
	return cell.clamp(Vector2i.ZERO, Vector2i(last, last))


func _chance(probability: float) -> bool:
	return _rng.randf() < probability


func _pick_random(items: Array) -> Variant:
	return items[_rng.randi_range(0, items.size() - 1)]


## Removes a random item and returns it.
func _take_random(items: Array) -> Variant:
	return items.pop_at(_rng.randi_range(0, items.size() - 1))

#endregion
