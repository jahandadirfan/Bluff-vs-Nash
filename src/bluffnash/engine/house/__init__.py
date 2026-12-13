"""House rules: the friends-table variant of Bluff (D26). The single implementation of these rules.

Shares cards, actions and public events with the research rules in ``bluffnash.engine``, which are
untouched: calling as a turn action and playing on for places change the turn structure enough
that one state machine for both would make each harder to read and to trust.
"""
