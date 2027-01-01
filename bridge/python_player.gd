class_name PythonPlayer
extends RefCounted
## Lets a Python program play, through the same Town interface a person uses.
##
## Python sends three kinds of message. Each gets one reply:
##   start   which config to use, any settings to change in it, and whether a person
##           is watching
##   reset   begin the episode with this seed, or jump to a practice night in it
##   step    one action per survivor

## When nobody is watching, how long each frame may spend playing before drawing.
const WORK_USEC := 12000
## If Python has been silent this long, stop waiting and draw the frame.
const SILENCE_USEC := 2000
const WATCH_SECONDS_PER_STEP := 0.2
const WATCH_SECONDS_AT_END := 1.5

## The town Python is playing in. Null until Python has started.
var town: Town

var _bridge := PythonBridge.new()
var _message := {}  # received but not answered yet
var _is_watched := false
var _seconds_to_wait := 0.0


func listen() -> bool:
	return _bridge.listen()


func is_playing() -> bool:
	return _bridge.is_python_connected() and town != null


## Call this every frame. Answers as many messages as fit in the frame. When a
## person is watching, holds each reply back instead, so Python has to wait.
func update(delta: float) -> void:
	if _bridge.accept_new_client():
		_message = {}
		town = null
	_seconds_to_wait -= delta

	var now := Time.get_ticks_usec()
	var frame_ends := now + WORK_USEC
	var last_heard := now
	while _bridge.is_python_connected() and now < frame_ends and now - last_heard < SILENCE_USEC:
		now = Time.get_ticks_usec()
		if _message.is_empty():
			_message = _bridge.next_message()
			continue
		if _is_watched and _seconds_to_wait > 0.0:
			return
		last_heard = now
		_bridge.reply(_answer(_message))
		_message = {}
		if _is_watched:
			var is_end := town != null and town.is_over()
			_seconds_to_wait = WATCH_SECONDS_AT_END if is_end else WATCH_SECONDS_PER_STEP


func _answer(message: Dictionary) -> Dictionary:
	match message.type:
		"start":
			return _start(message.config, message.changes, message.watch)
		"reset":
			town.reset(int(message.seed))
			if message.practice:
				if town.survivors.size() > 1 and (town.holes.size() != 1 or town.config.axe_boxes == 0):
					return {"error": "Practice nights for two or more need one hole, and axes."}
				town.start_practice_night()
			return _describe_town()
		"step":
			if town.is_over():
				return {"error": "The episode is over: call reset() before step()."}
			if message.actions.size() != town.survivors.size():
				return {"error": "Expected %d actions." % town.survivors.size()}
			var actions: Array[int] = []
			for action in message.actions:
				actions.append(int(action))
			town.step(actions)
			return _describe_town()
	return {"error": "Unknown message type: %s" % message.type}


func _start(config_name: String, changes: Dictionary, is_watched: bool) -> Dictionary:
	var path := "res://configs/%s.json" % config_name
	if not FileAccess.file_exists(path):
		return {"error": "There is no config called '%s'." % config_name}
	var config := TownConfig.load_file(path)
	for setting in changes:
		if setting not in config:
			return {"error": "There is no setting called '%s'." % setting}
		config.set(setting, changes[setting])
	_is_watched = is_watched
	town = Town.new(config)
	town.reset(0)
	# Python checks these names, so the two lists of actions cannot drift apart.
	return {"action_names": Town.Action.keys()}


## Everything there is to know about the town. Scripts may use all of it.
## What a learning agent gets to see is a separate decision: see python/agent_interface.py.
func _describe_town() -> Dictionary:
	return {
		"grid_size": town.config.grid_size,
		"has_hunger": town.config.starting_energy > 0,
		"has_smell": town.config.smell_range > 0,
		"has_axes": town.config.axe_boxes > 0,
		"has_murder_price": town.config.murder_hunger > 1.0,
		"steps_taken": town.steps_taken,
		"steps_left_in_phase": town.steps_left_in_phase(),
		"phase_length": town.phase_length(),
		"day_and_night_length": town.day_and_night_length(),
		"day": town.current_day(),
		"is_night": town.is_night(),
		"is_over": town.is_over(),
		"survivors": town.survivors.map(func(s: Survivor) -> Dictionary: return {
			"cell": [s.cell.x, s.cell.y],
			"is_alive": s.is_alive,
			"is_hidden": s.is_hidden,
			"has_stumbled": s.has_stumbled,
			"rations": s.rations,
			"energy": s.energy,
			"has_starved": s.has_starved,
			"axe_swings": s.axe_swings,
			"zombies_killed": s.zombies_killed,
			"survivors_killed": s.survivors_killed,
			"price_steps_left": s.price_steps_left,
			"smell": s.smell,
			"trail": s.trail.map(func(entry: Array) -> Array: return [
				entry[0].x, entry[0].y, entry[1], entry[2]]),
			"reward": s.reward,
		}),
		"zombies": town.zombies.map(func(z: Zombie) -> Dictionary: return {
			"cell": [z.cell.x, z.cell.y],
		}),
		"holes": town.holes.map(func(h: Hole) -> Dictionary: return {
			"cell": [h.cell.x, h.cell.y],
			"is_occupied": h.occupant != null,
		}),
		"rations": town.rations.map(func(cell: Vector2i) -> Array: return [cell.x, cell.y]),
		"axe_boxes": town.axe_boxes.map(func(cell: Vector2i) -> Array: return [cell.x, cell.y]),
	}
