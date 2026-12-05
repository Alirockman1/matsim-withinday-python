NON_ZONE_BITS = 12
STATE_HAS_ZONE = True
STATE_HAS_PREVIOUS_MODE = False

def _as_bool(value, default=True):
    if value is None:
        return default
    return str(value).strip().lower() not in ("false", "0", "no", "off", "")

def configure_state(config_data=None):
    """Read the state options once per session. Key `stateHasZone` in the config sent by Java,
    otherwise env var STATE_HAS_ZONE, otherwise True (zones stay in the state)."""
    global STATE_HAS_ZONE, NON_ZONE_BITS
    config_data = config_data or {}
    STATE_HAS_ZONE = _as_bool(config_data.get("stateHasZone"), True)
    STATE_HAS_PREVIOUS_MODE = _as_bool(config_data.get("previousMode"), True)
    NON_ZONE_BITS = int(config_data.get("nonZoneBits", NON_ZONE_BITS))

def strip_zone_bits(bits):
    """Drop the current- and target-zone bits (everything before the trailing NON_ZONE_BITS)."""
    zone_total = len(bits) - NON_ZONE_BITS
    if zone_total < 0 or zone_total % 2 != 0:
        raise ValueError(f"Cannot locate zone bits: state has {len(bits)} bits, expected 2*zone_bits + {NON_ZONE_BITS}")
    return list(bits[zone_total:])

def prepare_state(agent_id, data, trip_memory):
    feature_map = data.features
    agent_trip_memory = trip_memory.get(agent_id)

    state = list(feature_map["rawBitStateRepresentation"])

    if not STATE_HAS_ZONE:
        state = strip_zone_bits(state) 

    if STATE_HAS_PREVIOUS_MODE:
        mode_choice_list = sorted(list(data.possibleModeSet))
        mode_choice_list.insert(0, "none")

        if agent_trip_memory and len(agent_trip_memory) > 0:
            previous_mode = agent_trip_memory.get("mode")
        else:
            previous_mode = "none"

        idx = mode_choice_list.index(previous_mode)
        bit_width = max(1, (len(mode_choice_list) - 1).bit_length())
        bin_str = format(idx, f"0{bit_width}b")

        mode_bits = [int(bit) for bit in bin_str]
        state.extend(mode_bits)

    new_state = tuple(state)

    if agent_trip_memory:
        previous_state = agent_trip_memory.get("state")
        previous_action = agent_trip_memory.get("mode")
    else:
        previous_state = None
        previous_action = None
    
    trip_memory[agent_id] = {
        "state": new_state,                             # Current state (S_t)
        "previous_state": previous_state,               # Older state (S_{t-1})
        "previous_mode": previous_action,               # Older action (A_{t-1})
        "available_modes": data.possibleModeSet,
        "full_data": data,
        "action_history": agent_trip_memory.get("action_history", []) if agent_trip_memory else [],
        "reward_history": agent_trip_memory.get("reward_history", []) if agent_trip_memory else [],
        "population": data.subpopulation
    }

    return new_state

def get_chosen_action(agent_id, agent, trip_memory, dataset):
    memory = trip_memory.get(agent_id)
    iteration = memory['full_data'].simulationIteration
    
    if not memory: 
        return "pedestrian"
    
    # Update the epsilon value for the iteration
    if dataset != "test":
        agent.decay_epsilon(iteration, state=memory['state'])
        mode = agent.choose_action_train(memory['state'], memory['available_modes'])
    else:
        mode = agent.choose_action_evaluation(memory['state'], memory['available_modes'])

    memory["mode"] = mode
    memory["action_history"].append(mode)
    
    return mode
