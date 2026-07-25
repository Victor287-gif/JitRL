from src.residual_coverage import ResidualCoverageMemory


def episode(state, action, reasoning, reward=5):
    return {
        "final_score": reward,
        "step_score_source": "llm_reflective",
        "evaluator_valid_steps": 1,
        "evaluator_fallback_reason": None,
        "steps": [
            {
                "step_num": 0,
                "state": state,
                "action": action,
                "delta_score": reward,
                "llm_reasoning": reasoning,
            }
        ],
    }


def test_merges_realistic_library_action_aliases():
    rare_room = (
        'Rare Books Room. The shelves are nearly bare. '
        'You can see a biography of Graham Nelson here.'
    )
    lobby_long = (
        "Lobby circulation desk security gates card catalog. "
        "You can see a circulation desk attendant here."
    )
    lobby_short = (
        "Lobby. The circulation attendant says you should go home."
    )
    stacks_closed = (
        "Second Floor Stacks shelves. A heavy wooden door bars "
        "the rare books room."
    )
    stacks_open = (
        "Second Floor Stacks shelves. The rare books door stands open."
    )
    memory = ResidualCoverageMemory.from_episodes(
        [
            episode(
                rare_room,
                "take nelson",
                "Taking the Graham Nelson biography completes the objective.",
            ),
            episode(
                rare_room,
                "take graham",
                "This is a major success tied to the biography.",
            ),
            episode(
                lobby_long,
                "give card id",
                "The ID card obtains the key from the attendant.",
            ),
            episode(
                lobby_short,
                "give attendant card",
                "The card exchange with the attendant provides the key.",
            ),
            episode(
                stacks_closed,
                "look in books",
                "Searching the shelves finds Debt of Honor.",
            ),
            episode(
                stacks_open,
                "look in stacks",
                "Looking through the stacks discovers Debt of Honor.",
            ),
        ]
    )

    action_sets = [
        set(prototype.successful_actions)
        for prototype in memory.achievements.values()
    ]

    assert {"take nelson", "take graham"} in action_sets
    assert {"give card id", "give attendant card"} in action_sets
    assert {"look in books", "look in stacks"} in action_sets
    assert len(memory.achievements) == 3
