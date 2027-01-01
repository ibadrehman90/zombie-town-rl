class_name PythonBridge
extends RefCounted
## Lets a Python program talk to this game over a local network socket.
##
## Python always speaks first, and every message gets exactly one reply.
## A message is one line of text containing JSON, for example:
##   Python sends:   {"type": "step", "actions": [4]}
##   Godot replies:  {"steps_taken": 1, "is_night": false, ...}
##
## This file only moves messages. python_player.gd decides what they mean.

const PORT := 11010

var _server := TCPServer.new()
var _client: StreamPeerTCP
var _received := ""


## Starts waiting for Python. Returns false if the port is already taken,
## which usually means another copy of the game is open.
func listen() -> bool:
	return _server.listen(PORT, "127.0.0.1") == OK


func is_python_connected() -> bool:
	return _client != null


## Returns true if a new Python program just connected. It replaces any old one.
func accept_new_client() -> bool:
	if not _server.is_connection_available():
		return false
	disconnect_client()
	_client = _server.take_connection()
	_client.set_no_delay(true)  # send small messages at once, don't batch them
	return true


## Returns the next message, or an empty Dictionary if none has arrived.
func next_message() -> Dictionary:
	if _client == null:
		return {}
	_client.poll()
	if _client.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		disconnect_client()
		return {}

	# A message can arrive in pieces, so collect text until there is a full line.
	var waiting := _client.get_available_bytes()
	if waiting > 0:
		_received += _client.get_utf8_string(waiting)
	var line_end := _received.find("\n")
	if line_end == -1:
		return {}
	var line := _received.left(line_end)
	_received = _received.substr(line_end + 1)

	var message = JSON.parse_string(line)
	if not (message is Dictionary and message.has("type")):
		push_error("Expected a JSON message with a type, got: " + line)
		disconnect_client()
		return {}
	return message


func reply(answer: Dictionary) -> void:
	_client.put_data((JSON.stringify(answer) + "\n").to_utf8_buffer())


func disconnect_client() -> void:
	if _client != null:
		_client.disconnect_from_host()
	_client = null
	_received = ""
