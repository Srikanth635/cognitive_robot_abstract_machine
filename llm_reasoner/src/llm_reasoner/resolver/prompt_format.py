"""
The resolver's prompt vocabulary: the sections its prompts are made of, the rules its
model answers by, and the keys of the data its prompts hold.
"""

from __future__ import annotations

from enum import StrEnum


# %% sections
class PromptSection(StrEnum):
    """
    The sections a prompt is made of, each named by its tag.
    """

    ROLE = "role"
    """
    What the model is asked to do.
    """

    INPUTS = "inputs"
    """
    What each section of a request means.
    """

    RULES = "rules"
    """
    How the model answers.
    """

    REQUEST = "request"
    """
    The query, stated in English.
    """

    TASK = "task"
    """
    What the caller is trying to achieve.
    """

    SOURCE = "source"
    """
    The definition of a type holding slots.
    """

    DESCRIPTION = "description"
    """
    The docstring of a type holding slots.
    """

    SLOTS = "slots"
    """
    The open slots, as data.
    """

    GIVEN = "given"
    """
    The values the query fixes, as data.
    """

    DEFAULTS = "defaults"
    """
    The fields the query leaves to defaults that may be replaced, as data.
    """

    FIXED = "fixed"
    """
    The fields the query leaves to defaults that always stay, as data: those inherited
    from the classes the queried class specialises and those no model can state.
    """

    NAMED_IN_CONDITIONS = "named_in_conditions"
    """
    The individuals the query's conditions name, by their handles, as data.
    """

    OUTPUT = "output"
    """
    The shape of the answer.
    """

    REJECTED_ANSWER = "rejected_answer"
    """
    An earlier answer that was refused.
    """

    REJECTION = "rejection"
    """
    Why the earlier answer was refused, as data.
    """


class BlockAttribute(StrEnum):
    """
    The attributes a section's tag may carry.
    """

    TYPE = "type"
    """
    The type a section belongs to.
    """

    KIND = "kind"
    """
    The kind of rejection a section states.
    """


# %% rules
class RuleName(StrEnum):
    """
    The rules a model answers by, each named for what it governs.
    """

    ANSWER_FORMAT = "answer_format"
    """
    How the answer is written as a whole.
    """

    ELEMENT_KEYS = "element_keys"
    """
    Which keys each element of the answer holds.
    """

    VALUE_SLOT = "value_slot"
    """
    How a slot taking a plain value is answered.
    """

    DEFAULT = "default"
    """
    What a slot's default stands for.
    """

    UNION = "union"
    """
    How a slot accepting several types is answered.
    """

    KIND_SLOT = "kind_slot"
    """
    How a slot asking for a kind is answered.
    """

    REFERENT_SLOT = "referent_slot"
    """
    How a slot asking for an individual is answered.
    """

    NO_FITTING_CANDIDATE = "no_fitting_candidate"
    """
    How to say that no candidate of a slot fits.
    """

    EQUALLY_FITTING = "equally_fitting"
    """
    How to say that several candidates of a slot fit equally.
    """

    UNSATISFIABLE = "unsatisfiable"
    """
    How to say that the request's conditions cannot all hold.
    """

    CONDITIONS = "conditions"
    """
    How the request's conditions bind the answer.
    """

    GIVEN = "given"
    """
    How the values the query fixes are used.
    """

    CANDIDATES = "candidates"
    """
    How the elements of the answer differ, and how many there are.
    """

    WHY = "why"
    """
    What the explanation of an element says.
    """

    REPAIR = "repair"
    """
    How a refused answer is answered again.
    """


# %% data keys
class SlotKey(StrEnum):
    """
    The keys of a slot's entry in the slots section, and of a given value's entry.
    """

    PATH = "path"
    """
    The slot's access path, which is also its key in the answer.
    """

    TYPE = "type"
    """
    The name of the slot's declared type.
    """

    MEANING = "meaning"
    """
    The slot's docstring.
    """

    WITHIN = "within"
    """
    The nested description the slot is filled through, when it sits inside one.
    """

    ACCEPTS = "accepts"
    """
    What the slot may be answered with.
    """

    DEFAULT = "default"
    """
    The value the slot's class uses when none is given.
    """

    CANDIDATES = "candidates"
    """
    The individuals or kinds the slot chooses from.
    """

    VALUE = "value"
    """
    The value the query gives for a slot.
    """


class AcceptKey(StrEnum):
    """
    The keys of one entry of what a slot accepts.
    """

    TYPE = "type"
    """
    A kind of value accepted.
    """

    ENUM = "enum"
    """
    The names of the enum members accepted.
    """

    HOLDS = "holds"
    """
    What an accepted value names, such as a candidate's token.
    """

    FORM = "form"
    """
    The type an accepted object states a value of, in the form a sub-agent states it.
    """


class AcceptedType(StrEnum):
    """
    The kinds of value a slot may accept.
    """

    NUMBER = "number"
    """
    A JSON number.
    """

    STRING = "string"
    """
    A JSON string.
    """

    BOOLEAN = "boolean"
    """
    A JSON boolean.
    """

    OBJECT = "object"
    """
    A JSON object.
    """

    NULL = "null"
    """
    Nothing, leaving the slot empty.
    """


class CandidateReference(StrEnum):
    """
    How an answer names one of a slot's candidates.
    """

    TOKEN = "token"
    """
    By the integer token it is listed under.
    """

    HANDLE = "handle"
    """
    By the handle a sub-agent names it by.
    """


class CandidateKey(StrEnum):
    """
    The keys describing the candidates of a slot.
    """

    COUNT = "count"
    """
    How many candidates the slot has.
    """

    LISTED = "listed"
    """
    The candidates themselves.
    """

    TOKEN = "token"
    """
    The integer token a listed candidate is answered with.
    """

    DESCRIPTION = "description"
    """
    What a listed candidate is, line by line.
    """


# %% answer schema
class SchemaKey(StrEnum):
    """
    The JSON schema keywords the output section uses.
    """

    TYPE = "type"
    """
    The type of the value described.
    """

    ITEMS = "items"
    """
    What each element of an array is.
    """

    MIN_ITEMS = "minItems"
    """
    The fewest elements an array holds.
    """

    MAX_ITEMS = "maxItems"
    """
    The most elements an array holds.
    """

    PROPERTIES = "properties"
    """
    The keys of an object and what each holds.
    """

    REQUIRED = "required"
    """
    The keys an object must hold.
    """

    ADDITIONAL_PROPERTIES = "additionalProperties"
    """
    Whether an object may hold keys not named.
    """


class SchemaType(StrEnum):
    """
    The JSON schema types the output section uses.
    """

    ARRAY = "array"
    """
    A JSON array.
    """

    OBJECT = "object"
    """
    A JSON object.
    """

    STRING = "string"
    """
    A JSON string.
    """
