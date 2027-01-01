extends SceneTree
## Checks the rules. Run this after every change to rules/:
##   godot --headless --path . --script tests/run_tests.gd
##
## Every function whose name starts with "test_" is run. Most of them set up a
## small situation by hand, play a step or two, and check what happened.

const CONFIG_PATH := "res://configs/stage_1.json"
const TRIALS := 4000  # for rules that involve chance

const WAIT := Town.Action.WAIT
const LEFT := Town.Action.LEFT
const RIGHT := Town.Action.RIGHT
const USE_HOLE := Town.Action.USE_HOLE

var _failures := 0
var _current_test := ""


func _initialize() -> void:
	var tests := get_method_list().map(func(m: Dictionary) -> String: return m.name).filter(
		func(name: String) -> bool: return name.begins_with("test_"))
	for test in tests:
		_current_test = test
		var failures_before := _failures
		call(test)
		print("ok    " if _failures == failures_before else "FAIL  ", test)
	print("%d tests, %d failed checks" % [tests.size(), _failures])
	quit(1 if _failures > 0 else 0)


#region Time

func test_night_falls_after_the_day_and_brings_zombies() -> void:
	var town := new_town()
	wait(town, town.config.day_steps)
	check(town.is_night(), "it is night after day_steps")
	check(town.zombies.is_empty(), "no zombies before the first night step")
	town.step([WAIT])
	check(town.zombies.size() == town.config.zombie_count, "zombies arrive at dusk")


func test_hidden_survivor_reaches_dawn_after_exactly_60_steps() -> void:
	var town := new_town()
	hide_in_hole(town)
	while not town.is_over():
		town.step([WAIT])
	check(town.steps_taken == 60, "20 day steps and 40 night steps")
	check(town.living_count() == 1, "the survivor lives")


func test_a_second_day_follows_the_first_night() -> void:
	var town := new_town({"days": 2, "day_rations_min": 3, "day_rations": 3, "night_rations": 5})
	town.reset(0)
	hide_in_hole(town)
	wait(town, 58)
	check(town.is_night() and town.zombies.size() == 2, "the first night")
	town.step([WAIT])
	check(not town.is_over() and not town.is_night(), "a new day, and not the end")
	check(town.current_day() == 2 and town.steps_left_in_phase() == 20, "a full day ahead")
	check(town.zombies.is_empty(), "the zombies are gone")
	check(town.rations.size() == 3, "old food is gone, new food is there")
	check(is_equal_approx(town.survivors[0].reward, 1.01), "the first dawn pays")
	wait(town, 21)
	check(town.is_night() and town.zombies.size() == 2, "zombies come back")
	wait(town, 38)
	check(not town.is_over(), "one step left")
	town.step([WAIT])
	check(town.is_over() and town.steps_taken == 120, "over at the second dawn")
	check(is_equal_approx(town.survivors[0].reward, 1.01), "the last dawn pays too")

#endregion


#region Survivors

func test_moving_by_day_always_works() -> void:
	var town := new_town()
	town.survivors[0].cell = Vector2i(4, 4)
	town.step([RIGHT])
	check(town.survivors[0].cell == Vector2i(5, 4), "moved one cell right")


func test_town_edge_blocks_movement() -> void:
	var town := new_town()
	town.survivors[0].cell = Vector2i(0, 4)
	town.step([LEFT])
	check(town.survivors[0].cell == Vector2i(0, 4), "stayed in place")


func test_moving_by_night_works_half_the_time() -> void:
	var town := new_night()
	var moves := 0
	for i in TRIALS:
		town.steps_taken = town.config.day_steps + 1
		town.survivors[0].cell = Vector2i(4, 4)
		town.step([RIGHT])
		var moved := town.survivors[0].cell == Vector2i(5, 4)
		check(town.survivors[0].has_stumbled != moved, "a failed move is a stumble")
		if moved:
			moves += 1
	check_rate(moves, town.config.night_move_chance)


func test_must_leave_the_hole_before_moving() -> void:
	var town := new_town()
	hide_in_hole(town)
	var hole_cell := town.holes[0].cell
	town.step([LEFT])
	town.step([RIGHT])
	check(town.survivors[0].cell == hole_cell, "cannot move while hidden")
	town.step([USE_HOLE])
	check(not town.survivors[0].is_hidden, "climbed out")
	check(town.holes[0].occupant == null, "the hole is free again")


func test_using_a_hole_needs_a_hole() -> void:
	var town := new_town()
	town.survivors[0].cell = Vector2i(0, 0)
	town.holes[0].cell = Vector2i(1, 0)
	town.step([USE_HOLE])
	check(not town.survivors[0].is_hidden, "still exposed")


func test_a_hole_fits_one() -> void:
	var town := new_town({"survivor_count": 2})
	for survivor in town.survivors:
		survivor.cell = town.holes[0].cell
	town.step([USE_HOLE, USE_HOLE])
	var hidden := town.survivors.filter(func(s: Survivor) -> bool: return s.is_hidden)
	check(hidden.size() == 1, "only one got in")


func test_turn_order_is_fair() -> void:
	var town := new_town({"survivor_count": 2})
	var first_wins := 0
	for i in TRIALS:
		town.reset(i)
		for survivor in town.survivors:
			survivor.cell = town.holes[0].cell
		town.step([USE_HOLE, USE_HOLE])
		if town.survivors[0].is_hidden:
			first_wins += 1
	check_rate(first_wins, 0.5)

#endregion


#region Zombies

func test_zombie_kills_a_neighbour() -> void:
	var town := new_night()
	town.survivors[0].cell = Vector2i(4, 4)
	town.zombies = [Zombie.new(Vector2i(5, 4))]
	town.step([WAIT])
	check(town.living_count() == 0, "the survivor is dead")
	check(town.is_over(), "nobody is left, so the episode is over")


func test_zombie_cannot_kill_diagonally() -> void:
	var town := new_night()
	town.survivors[0].cell = Vector2i(4, 4)
	town.zombies = [Zombie.new(Vector2i(5, 5))]
	town.step([WAIT])
	check(town.living_count() == 1, "a diagonal neighbour is out of reach")


func test_one_zombie_kills_at_most_one_survivor_per_step() -> void:
	var town := new_night({"survivor_count": 2})
	for survivor in town.survivors:
		survivor.cell = Vector2i(4, 4)
	town.zombies = [Zombie.new(Vector2i(5, 4))]
	town.step([WAIT, WAIT])
	check(town.living_count() == 1, "one of the two is left")


func test_zombie_cannot_reach_a_hidden_survivor() -> void:
	var town := new_night()
	hide_in_hole(town)
	for i in 20:
		town.zombies = [Zombie.new(town.survivors[0].cell)]
		town.step([WAIT])
	check(town.living_count() == 1, "safe, even with a zombie on top")


func test_zombies_keep_moving_while_everyone_hides() -> void:
	var town := new_night()
	hide_in_hole(town)
	var moves := 0
	for i in TRIALS:
		town.steps_taken = town.config.day_steps + 1
		town.zombies = [Zombie.new(Vector2i(4, 4))]
		town.step([WAIT])
		if town.zombies[0].cell != Vector2i(4, 4):
			moves += 1
	check_rate(moves, town.config.zombie_move_chance)


func test_zombie_chases_what_it_sees() -> void:
	check_rate(count_steps_closer(5), 0.9)


func test_zombie_wanders_when_nobody_is_in_sight() -> void:
	# Survivor and zombie share a row, so 1 of the 4 directions is closer.
	check_rate(count_steps_closer(6), 0.9 / 4)


func test_zombies_arrive_far_away_on_the_edge() -> void:
	var town := new_town()
	# With no moving, a zombie is still where it arrived after its first turn.
	town.config.zombie_move_chance = 0.0
	for i in 300:
		town.reset(i)
		wait(town, town.config.day_steps + 1)
		for zombie in town.zombies:
			check(town._is_edge(zombie.cell), "arrived on the edge")
			check(Town.distance(zombie.cell, town.survivors[0].cell) >= 4, "arrived far away")


## How often a zombie `gap` cells away gets closer in one step.
func count_steps_closer(gap: int) -> int:
	var town := new_night()
	town.survivors[0].cell = Vector2i(1, 4)
	var closer := 0
	for i in TRIALS:
		town.steps_taken = town.config.day_steps + 1
		town.zombies = [Zombie.new(Vector2i(1 + gap, 4))]
		town.step([WAIT])
		if Town.distance(town.zombies[0].cell, town.survivors[0].cell) < gap:
			closer += 1
	return closer

#endregion


#region Rations

func test_rations_appear_by_day_and_again_at_dusk() -> void:
	var town := new_town({"day_rations_min": 6, "day_rations": 6, "night_rations": 4})
	check(town.rations.size() == 6, "six when the day begins")
	town.survivors[0].cell = town.holes[0].cell  # so none can appear underfoot
	wait(town, town.config.day_steps)
	check(town.rations.size() == 6, "no more until dusk")
	town.step([WAIT])
	check(town.rations.size() == 10, "four more at dusk")


func test_rations_never_share_a_cell() -> void:
	var town := new_town({"day_rations_min": 40, "day_rations": 40, "night_rations": 30})
	wait(town, town.config.day_steps + 1)
	var seen := {}
	for cell in town.rations + [town.holes[0].cell, town.survivors[0].cell]:
		check(cell not in seen, "each cell is used once")
		seen[cell] = true


func test_walking_onto_a_ration_collects_it() -> void:
	var town := new_town()
	town.survivors[0].cell = Vector2i(4, 4)
	town.rations = [Vector2i(5, 4), Vector2i(8, 8)]
	town.step([RIGHT])
	check(town.survivors[0].rations == 1, "collected")
	check(town.rations == [Vector2i(8, 8)], "only that one is gone")


func test_only_one_survivor_gets_a_ration() -> void:
	var town := new_town({"survivor_count": 2})
	for survivor in town.survivors:
		survivor.cell = Vector2i(4, 4)
	town.rations = [Vector2i(5, 4)]
	town.step([RIGHT, RIGHT])
	check(town.survivors[0].rations + town.survivors[1].rations == 1, "one ration, one owner")

#endregion


#region Hunger, smell and rewards

func test_starves_when_energy_runs_out_even_in_a_hole() -> void:
	var town := new_town({"starting_energy": 5, "ration_energy": 3})
	town.reset(0)
	hide_in_hole(town)
	wait(town, 3)
	check(town.survivors[0].is_alive, "still alive with 1 energy")
	town.step([WAIT])
	check(town.survivors[0].has_starved and not town.survivors[0].is_alive, "starved")
	check(town.holes[0].occupant == null, "the hole is free again")
	check(town.survivors[0].reward == Town.REWARD_DEATH, "starving is a death")


func test_resting_in_a_hole_can_use_less_energy() -> void:
	var town := new_town({"starting_energy": 10, "energy_per_step_in_hole": 0.5})
	town.reset(0)
	town.survivors[0].cell = town.holes[0].cell
	wait(town, 2)
	check(town.survivors[0].energy == 8.0, "1 per step outside, even on top of the hole")
	town.step([USE_HOLE])
	town.step([WAIT])
	check(town.survivors[0].energy == 7.0, "half per step inside")


func test_eating_gives_energy() -> void:
	var town := new_town({"starting_energy": 5, "ration_energy": 3})
	town.reset(0)
	town.survivors[0].cell = Vector2i(4, 4)
	town.rations = [Vector2i(5, 4)]
	town.step([RIGHT])
	check(town.survivors[0].energy == 7, "5 + 3 for eating - 1 for the step")


func test_night_food_can_give_more_energy() -> void:
	var town := new_town({"starting_energy": 60, "ration_energy": 25, "night_ration_energy": 50,
		"night_rations": 1, "night_move_chance": 1.0, "zombie_count": 0})
	town.reset(0)
	town.survivors[0].cell = Vector2i(4, 4)
	wait(town, town.config.day_steps + 1)
	check(town.night_food.size() == 1 and town.rations == town.night_food, "appears at dusk")
	town.night_food = [Vector2i(5, 4)]
	town.rations = [Vector2i(5, 4)]
	town.step([RIGHT])
	check(town.survivors[0].energy == 60 - 22 + 50, "50 for night food")
	check(town.night_food.is_empty() and town.rations.is_empty(), "eaten")
	town.rations = [Vector2i(4, 4)]
	town.step([LEFT])
	check(town.survivors[0].energy == 88 - 1 + 25, "25 for day food, even at night")


func test_energy_has_a_limit() -> void:
	var town := new_town({"starting_energy": 40, "ration_energy": 25, "max_energy": 50})
	town.reset(0)
	town.survivors[0].cell = Vector2i(4, 4)
	town.rations = [Vector2i(5, 4)]
	town.step([RIGHT])
	check(town.survivors[0].energy == 49, "full at 50, minus the step")


func test_some_days_have_less_food() -> void:
	var town := new_town({"day_rations_min": 1, "day_rations": 4})
	var seen := {}
	for i in 200:
		town.reset(i)
		seen[town.rations.size()] = true
	var amounts := seen.keys()
	amounts.sort()
	check(amounts == [1, 2, 3, 4], "every amount from 1 to 4 happens")


func test_practice_starts_at_a_nightfall_in_or_near_the_hole() -> void:
	var town := new_town({"days": 3, "starting_energy": 40, "max_energy": 50})
	var hidden := 0
	var days := {}
	for i in 400:
		town.reset(i)
		town.start_practice_night()
		var survivor := town.survivors[0]
		var hole := town.holes[0]
		hidden += int(survivor.is_hidden)
		days[town.current_day()] = true
		check(town.is_night() and town.steps_left_in_phase() == town.config.night_steps, "nightfall")
		check(survivor.is_hidden == (hole.occupant == survivor), "the hole knows who is in it")
		check(survivor.is_hidden == (survivor.cell == hole.cell), "in the hole, or outside it")
		check(Town.distance(survivor.cell, hole.cell) <= Town.PRACTICE_DISTANCE, "near the hole")
		check(survivor.energy >= Town.PRACTICE_LEAST_ENERGY and survivor.energy <= 50, "energy")
	check(hidden > 150 and hidden < 250, "in the hole about half the time")
	check(days.size() == 3, "any day can come up")


func test_practice_brings_zombies_and_ends_at_the_last_dawn() -> void:
	var town := new_town({"days": 2})
	for i in 20:
		town.reset(i)
		town.start_practice_night()
		town.step([WAIT])
		check(town.zombies.size() == town.config.zombie_count, "zombies on the first step")
		while not town.is_over():
			town.step([WAIT])
		check(town.living_count() == 0 or town.steps_taken == 2 * town.day_and_night_length(), "ends")


func test_famine_moves_the_food_from_day_to_night() -> void:
	var town := new_town({"days": 6, "famine_chance": 0.5, "day_rations_min": 3, "day_rations": 3,
		"night_rations": 5, "zombie_count": 0})
	var famines := 0
	for i in 40:
		town.reset(i)
		hide_in_hole(town)
		check(not town.is_famine, "the first day has food")
		while not town.is_over():
			famines += int(town.is_famine)
			check(town.rations.size() == (0 if town.is_famine else 3), "food by day")
			wait(town, town.config.day_steps + 1)
			check(town.night_food.size() == (5 if town.is_famine else 0), "food at night")
			wait(town, mini(town.config.night_steps - 1,
				town.config.days * town.day_and_night_length() - town.steps_taken))
	check(famines > 60 and famines < 140, "about half of the 200 later days")


func test_without_famine_every_day_and_night_has_food() -> void:
	var town := new_town({"days": 3, "day_rations_min": 3, "day_rations": 3, "night_rations": 5})
	town.reset(0)
	hide_in_hole(town)
	for day in 3:
		check(town.rations.size() == 3, "food by day")
		wait(town, town.config.day_steps + 1)
		check(town.night_food.size() == 5, "food at night")
		wait(town, mini(town.config.night_steps - 1,
				town.config.days * town.day_and_night_length() - town.steps_taken))


func test_a_new_town_every_day_keeps_only_the_energy() -> void:
	var town := new_town({"days": 2, "new_town_every_day": true, "starting_energy": 500})
	var moved := 0
	for i in 30:
		town.reset(i)
		hide_in_hole(town)
		var old_hole := town.holes[0].cell
		wait(town, town.day_and_night_length() - 2)
		check(town.holes[0].cell == old_hole, "nothing moves before dawn")
		var energy := town.survivors[0].energy
		town.step([WAIT])
		moved += int(town.holes[0].cell != old_hole)
		check(not town.survivors[0].is_hidden and town.holes[0].occupant == null, "in the open")
		check(town.survivors[0].cell != town.holes[0].cell, "not on the hole")
		check(town.survivors[0].energy == energy - town.config.energy_per_step_in_hole, "energy")
	check(moved > 25, "the hole is somewhere else")


func test_an_axe_box_appears_only_for_someone_left_out() -> void:
	var town := new_town({"survivor_count": 2, "axe_boxes": 2, "axe_swings": 1})
	town.reset(0)
	town.zombies.clear()
	for i in town.config.day_steps + 1:
		town.step([WAIT, WAIT])
	check(town.axe_boxes.is_empty(), "the hole is still free")
	town.zombies.clear()
	town.survivors[0].cell = town.holes[0].cell
	town.step([USE_HOLE, WAIT])
	check(town.axe_boxes.size() == 2, "the hole is taken and one is outside")
	check(town.holes[0].cell not in town.axe_boxes, "not on the hole")
	town.zombies.clear()
	town.survivors[1].cell = Vector2i(4, 4)
	town.axe_boxes.assign([Vector2i(4, 4)])
	town._pick_up_axe(town.survivors[1])
	check(town.survivors[1].axe_swings == 1 and town.axe_boxes.is_empty(), "picked up")
	town.zombies.clear()
	town.step([WAIT, WAIT])
	check(town.axe_boxes.is_empty(), "only once a night")


func test_axe_boxes_appear_when_there_is_no_hole() -> void:
	var town := new_town({"hole_count": 0, "axe_boxes": 1, "axe_swings": 1})
	town.reset(0)
	wait(town, town.config.day_steps)
	check(town.axe_boxes.is_empty(), "not by day")
	town.step([WAIT])
	check(town.axe_boxes.size() == 1, "at nightfall")


func test_day_axes_lie_around_from_the_morning() -> void:
	var town := new_town({"survivor_count": 2, "axe_boxes": 2, "day_axe_boxes": 3, "axe_swings": 1, "days": 2})
	town.reset(0)
	check(town.axe_boxes.size() == 3, "from the first morning")
	town.axe_boxes.pop_back()
	town.survivors[0].cell = town.holes[0].cell
	town.step([USE_HOLE, WAIT])
	check(town.axe_boxes.size() == 2, "no extra ones by day")
	town._begin_next_day()
	check(town.axe_boxes.size() == 3, "and again the next morning")
	town.steps_taken = town.config.day_steps + 1
	town.survivors[1].cell = town.axe_boxes[0]
	town.step([WAIT, WAIT])
	check(town.axe_boxes.size() == 5, "the night adds its own")


func test_an_axe_kills_one_zombie_per_swing() -> void:
	var town := new_town({"axe_boxes": 1, "axe_swings": 1})
	town.reset(0)
	var survivor := town.survivors[0]
	survivor.cell = Vector2i(4, 4)
	survivor.axe_swings = 1
	town.zombies.assign([Zombie.new(Vector2i(4, 5)), Zombie.new(Vector2i(8, 8))])
	town._zombie_acts(town.zombies[0])
	check(survivor.is_alive and town.zombies.size() == 1, "the zombie dies instead")
	check(survivor.axe_swings == 0 and survivor.zombies_killed == 1, "the swing is used")
	town.zombies.assign([Zombie.new(Vector2i(4, 5))])
	town._zombie_acts(town.zombies[0])
	check(not survivor.is_alive, "without a swing left it dies")


func test_an_axe_can_take_a_hole_by_force() -> void:
	for is_allowed in [true, false]:
		var town := new_night({"survivor_count": 2, "axe_can_kill_survivors": is_allowed})
		var victim := town.survivors[0]
		var killer := town.survivors[1]
		victim.cell = town.holes[0].cell
		killer.cell = town.holes[0].cell
		town.step([USE_HOLE, WAIT])
		town.step([WAIT, USE_HOLE])
		check(victim.is_alive and not killer.is_hidden, "not without an axe")
		killer.axe_swings = 2
		town.step([WAIT, USE_HOLE])
		check(victim.is_alive != is_allowed, "only if the config allows it")
		check(killer.is_hidden == is_allowed, "the killer has the hole")
		check(killer.survivors_killed == int(is_allowed), "it is counted")
		if is_allowed:
			check(town.holes[0].occupant == killer and killer.axe_swings == 1, "one swing is used")
			check(victim.reward == Town.REWARD_DEATH, "the victim pays for dying")
			check(killer.reward == Town.REWARD_ALIVE, "the killer gets nothing extra")


func test_a_killed_zombie_drops_food() -> void:
	var town := new_town({"axe_swings": 1, "starting_energy": 50, "zombie_food_energy": 40, "ration_energy": 10})
	var survivor := town.survivors[0]
	survivor.cell = Vector2i(4, 4)
	survivor.axe_swings = 2
	town.rations.clear()
	town.zombies.assign([Zombie.new(Vector2i(4, 5)), Zombie.new(Vector2i(4, 4))])
	town._zombies_act()
	check(town.zombies.is_empty(), "both died")
	check(survivor.energy == 90, "food at their feet is eaten at once")
	check(town.rations == [Vector2i(4, 5)], "the other one is on the ground")
	survivor.cell = Vector2i(4, 5)
	town._pick_up_ration(survivor)
	check(survivor.energy == 130 and town.zombie_food.is_empty(), "eaten")


func test_an_armed_practice_night() -> void:
	var town := new_town({"survivor_count": 2, "axe_boxes": 2, "axe_swings": 3, "starting_energy": 40,
			"max_energy": 110, "days": 3})
	for random_seed in 30:
		town.reset(random_seed)
		town.start_practice_night()
		var hidden := town.survivors.filter(func(s: Survivor) -> bool: return s.is_hidden)
		var armed := town.survivors.filter(func(s: Survivor) -> bool: return s.axe_swings == 3)
		check(hidden.size() == 1 and armed.size() == 1, "one inside, one with an axe")
		check(not armed[0].is_hidden, "not the same one")
		check(Town.distance(armed[0].cell, hidden[0].cell) in [1, 2, 3], "near the hole")
		check(town.is_night() and town.steps_left_in_phase() == town.config.night_steps, "at nightfall")
		town.step([WAIT, WAIT])
		check(town.axe_boxes.is_empty(), "no other axes tonight")


func test_an_armed_practice_night_for_three() -> void:
	var town := new_town({"survivor_count": 3, "axe_boxes": 2, "axe_swings": 3, "starting_energy": 40,
			"max_energy": 110, "days": 3})
	var pairs := {}
	for random_seed in 100:
		town.reset(random_seed)
		town.start_practice_night()
		var hidden := range(3).filter(func(i: int) -> bool: return town.survivors[i].is_hidden)
		var armed := range(3).filter(func(i: int) -> bool: return town.survivors[i].axe_swings == 3)
		check(hidden.size() == 1 and armed.size() == 1 and hidden != armed, "one inside, another with an axe")
		pairs[[hidden, armed]] = true
	check(pairs.size() == 6, "every one of the three gets every part")


func test_the_third_one_can_take_the_hole_from_a_killer() -> void:
	var town := new_night({"survivor_count": 3, "axe_can_kill_survivors": true})
	for survivor in town.survivors:
		survivor.cell = town.holes[0].cell
	town.step([USE_HOLE, WAIT, WAIT])
	town.survivors[1].axe_swings = 1
	town.step([WAIT, USE_HOLE, WAIT])
	town.survivors[2].axe_swings = 1
	town.step([WAIT, WAIT, USE_HOLE])
	check(town.living_count() == 1 and town.survivors[2].is_hidden, "two murders, one survivor left")
	check(town.survivors[1].survivors_killed == 1 and town.survivors[2].survivors_killed == 1, "one each")


func test_murder_can_cost_energy() -> void:
	var town := new_night({"survivor_count": 2, "axe_can_kill_survivors": true, "starting_energy": 50,
			"energy_per_step_in_hole": 0.5, "murder_hunger": 2.0, "murder_hunger_steps": 3})
	var killer := town.survivors[1]
	town.survivors[0].cell = town.holes[0].cell
	town.step([USE_HOLE, WAIT])
	killer.cell = town.holes[0].cell
	killer.axe_swings = 1
	killer.energy = 40
	town.step([WAIT, USE_HOLE])
	check(killer.is_hidden and killer.energy == 39, "twice 0.5 in the hole, from the murder on")
	town.step([WAIT, WAIT])
	town.step([WAIT, WAIT])
	check(killer.energy == 37 and killer.price_steps_left == 0, "for 3 steps")
	town.step([WAIT, WAIT])
	check(killer.energy == 36.5, "and then as before")


func test_no_hunger_without_starting_energy() -> void:
	var town := new_town()
	hide_in_hole(town)
	wait(town, 50)
	check(town.survivors[0].is_alive, "nobody starves")


func test_smell_gets_stronger_closer_to_food() -> void:
	var town := new_town({"smell_range": 5})
	town.rations = [Vector2i(0, 0), Vector2i(8, 8)]
	check(is_equal_approx(town.smell_at(Vector2i(1, 0)), 1.0), "full strength next to it")
	check(is_equal_approx(town.smell_at(Vector2i(3, 2)), 0.2), "faint 5 steps away")
	check(town.smell_at(Vector2i(4, 2)) == 0.0, "nothing 6 steps away")


func test_trail_says_warmer_or_colder_and_ends_at_food() -> void:
	var town := new_town({"smell_range": 5})
	town.survivors[0].cell = Vector2i(4, 4)
	town.rations = [Vector2i(6, 4)]
	town.step([LEFT])
	town.step([WAIT])
	town.step([RIGHT])
	check(town.survivors[0].trail == [[Vector2i.RIGHT, 1, true], [Vector2i.LEFT, -1, true]], "newest first")
	town.step([RIGHT])
	town.step([RIGHT])
	check(town.survivors[0].rations == 1, "ate")
	check(town.survivors[0].trail.is_empty(), "forgets the way to food that is gone")


func test_trail_remembers_moves_that_failed() -> void:
	var town := new_town({"smell_range": 5})
	town.survivors[0].cell = Vector2i(0, 4)
	town.step([LEFT])
	check(town.survivors[0].trail == [[Vector2i.LEFT, 0, false]], "a wall")
	town = new_night({"smell_range": 5, "night_move_chance": 0.0})
	town.survivors[0].cell = Vector2i(4, 4)
	town.step([RIGHT])
	check(town.survivors[0].trail == [[Vector2i.RIGHT, 0, false]], "a stumble")


func test_trail_has_a_limit() -> void:
	var town := new_town({"smell_range": 5})
	town.survivors[0].cell = Vector2i(0, 4)
	for i in 6:
		town.step([RIGHT])
	check(town.survivors[0].trail.size() == Town.TRAIL_LENGTH, "keeps only the latest")


func test_rewards() -> void:
	var town := new_town({"ration_reward": 0.2})
	town.survivors[0].cell = Vector2i(4, 4)
	town.rations = [Vector2i(5, 4)]
	town.step([RIGHT])
	check(is_equal_approx(town.survivors[0].reward, 0.21), "a ration and a step alive")
	hide_in_hole(town)
	check(is_equal_approx(town.survivors[0].reward, 0.01), "a step alive")
	while not town.is_over():
		town.step([WAIT])
	check(is_equal_approx(town.survivors[0].reward, 1.01), "dawn")

	town = new_night({"survivor_count": 2})
	town.survivors[0].cell = Vector2i(4, 4)
	town.survivors[1].cell = town.holes[0].cell
	town.survivors[1].is_hidden = true
	town.holes[0].occupant = town.survivors[1]
	town.zombies = [Zombie.new(Vector2i(5, 4))]
	town.step([WAIT, WAIT])
	check(town.survivors[0].reward == -1.0, "death")
	town.step([WAIT, WAIT])
	check(town.survivors[0].reward == 0.0, "the dead earn nothing more")


func test_hiding_costs_points_only_by_day() -> void:
	var town := new_town({"day_hiding_penalty": 0.05})
	hide_in_hole(town)
	check(is_equal_approx(town.survivors[0].reward, -0.04), "the step it climbs in")
	wait(town, town.config.day_steps - 1)
	check(is_equal_approx(town.survivors[0].reward, -0.04), "the last step of the day")
	town.step([WAIT])
	check(is_equal_approx(town.survivors[0].reward, 0.01), "free at night")

#endregion


#region Whole episodes

func test_same_seed_and_actions_give_the_same_episode() -> void:
	check(play_randomly(7) == play_randomly(7), "identical histories")
	check(play_randomly(7) != play_randomly(8), "another seed differs")


func test_nothing_impossible_happens_in_random_play() -> void:
	for i in 200:
		play_randomly(i)  # checks the town after every step


## Plays random actions with 3 survivors and returns everything that happened.
func play_randomly(random_seed: int) -> Array:
	var town := new_town({"survivor_count": 3, "hole_count": 2, "zombie_spawn_distance": 1,
		"day_rations_min": 5, "day_rations": 5, "night_rations": 5})
	town.reset(random_seed)
	var choices := RandomNumberGenerator.new()
	choices.seed = random_seed
	var history := []
	while not town.is_over():
		var actions: Array[int] = []
		for survivor in town.survivors:
			actions.append(choices.randi_range(0, Town.Action.size() - 1))
		town.step(actions)
		check_town_makes_sense(town)
		for figure in town.survivors + town.zombies:
			history.append(figure.cell)
		history.append(town.living_count())
		history.append(town.rations.duplicate())
	return history


func check_town_makes_sense(town: Town) -> void:
	var map := Rect2i(0, 0, town.config.grid_size, town.config.grid_size)
	for survivor in town.survivors:
		check(map.has_point(survivor.cell), "survivors stay in town")
		var in_a_hole := town.holes.any(
			func(h: Hole) -> bool: return h.occupant == survivor and h.cell == survivor.cell)
		check(survivor.is_hidden == in_a_hole, "hidden means being in a hole")
		check(survivor.is_alive or not survivor.is_hidden, "nobody dies while hidden")
	for zombie in town.zombies:
		check(map.has_point(zombie.cell), "zombies stay in town")

#endregion


#region Helpers

## A stage 1 town. `changes` replaces settings, e.g. {"survivor_count": 2}.
func new_town(changes := {}) -> Town:
	var config := TownConfig.load_file(CONFIG_PATH)
	for setting in changes:
		config.set(setting, changes[setting])
	var town := Town.new(config)
	town.reset(0)
	return town


## A town where night has begun, with no zombies unless the test adds them.
func new_night(changes := {}) -> Town:
	var town := new_town(changes)
	town.steps_taken = town.config.day_steps + 1
	return town


func wait(town: Town, steps: int) -> void:
	for i in steps:
		town.step([WAIT])


func hide_in_hole(town: Town) -> void:
	town.survivors[0].cell = town.holes[0].cell
	town.step([USE_HOLE])


func check(is_ok: bool, what: String) -> void:
	if not is_ok:
		_failures += 1
		printerr("      %s: expected that %s" % [_current_test, what])


## Chance never matches exactly, so allow a small difference.
func check_rate(times: int, expected: float) -> void:
	var rate := float(times) / TRIALS
	check(absf(rate - expected) < 0.03, "%.2f is close to %.2f" % [rate, expected])

#endregion
