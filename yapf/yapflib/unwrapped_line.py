# Copyright 2015 Google Inc. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""UnwrappedLine primitive for formatting.

An unwrapped line is the containing data structure produced by the parser. It
collects all nodes (stored in FormatToken objects) that could appear on a
single line if there were no line length restrictions. It's then used by the
parser to perform the wrapping required to comply with the style guide.
"""

from lib2to3 import pytree

from yapf.yapflib import format_token
from yapf.yapflib import pytree_utils
from yapf.yapflib import split_penalty
from yapf.yapflib import style


class UnwrappedLine(object):
  """Represents a single unwrapped line in the output.

  Attributes:
    depth: indentation depth of this line. This is just a numeric value used to
      distinguish lines that are more deeply nested than others. It is not the
      actual amount of spaces, which is style-dependent.
  """

  def __init__(self, depth, tokens=None):
    """Constructor.

    Creates a new unwrapped line with the given depth an initial list of tokens.
    Constructs the doubly-linked lists for format tokens using their built-in
    next_token and previous_token attributes.

    Arguments:
      depth: indentation depth of this line
      tokens: initial list of tokens
    """
    self.depth = depth
    self._tokens = tokens or []
    self.disable = False

    if self._tokens:
      # Set up a doubly linked list.
      for index, tok in enumerate(self._tokens[1:]):
        # Note, 'index' is the index to the previous token.
        tok.previous_token = self._tokens[index]
        self._tokens[index].next_token = tok

  def CalculateFormattingInformation(self):
    """Calculate the split penalty and total length for the tokens."""
    # Say that the first token in the line should have a space before it. This
    # means only that if this unwrapped line is joined with a predecessor line,
    # then there will be a space between them.
    self.first.spaces_required_before = 1
    self.first.total_length = len(self.first.value)

    prev_token = self.first
    prev_length = self.first.total_length
    for token in self._tokens[1:]:
      if (token.spaces_required_before == 0 and
          _SpaceRequiredBetween(prev_token, token)):
        token.spaces_required_before = 1

      # The split penalty has to be computed before {must|can}_break_before,
      # because these may use it for their decision.
      token.split_penalty += _SplitPenalty(prev_token, token)
      token.must_break_before = _MustBreakBefore(prev_token, token)
      token.can_break_before = (token.must_break_before or
                                _CanBreakBefore(prev_token, token))

      token.total_length = (
          prev_length + len(token.value) + token.spaces_required_before
      )

      prev_length = token.total_length
      prev_token = token

  ############################################################################
  # Token Access and Manipulation Methods                                    #
  ############################################################################

  def AppendToken(self, token):
    """Append a new FormatToken to the tokens contained in this line."""
    if self._tokens:
      token.previous_token = self.last
      self.last.next_token = token
    self._tokens.append(token)

  def AppendNode(self, node):
    """Convenience method to append a pytree node directly.

    Wraps the node with a FormatToken.

    Arguments:
      node: the node to append
    """
    assert isinstance(node, pytree.Leaf)
    self.AppendToken(format_token.FormatToken(node))

  @property
  def first(self):
    """Returns the first non-whitespace token."""
    return self._tokens[0]

  @property
  def last(self):
    """Returns the last non-whitespace token."""
    return self._tokens[-1]

  ############################################################################
  # Token -> String Methods                                                  #
  ############################################################################

  def AsCode(self, indent_per_depth=2):
    """Return a "code" representation of this line.

    The code representation shows how the line would be printed out as code.

    TODO(eliben): for now this is rudimentary for debugging - once we add
    formatting capabilities, this method will have other uses (not all tokens
    have spaces around them, for example).

    Arguments:
      indent_per_depth: how much spaces to indend per depth level.

    Returns:
      A string representing the line as code.
    """
    indent = ' ' * indent_per_depth * self.depth
    tokens_str = ' '.join(tok.value for tok in self._tokens)
    return indent + tokens_str

  def __str__(self):
    return self.AsCode()

  def __repr__(self):
    tokens_repr = ','.join(['{0}({1!r})'.format(tok.name, tok.value)
                            for tok in self._tokens])
    return 'UnwrappedLine(depth={0}, tokens=[{1}])'.format(self.depth,
                                                           tokens_repr)

  ############################################################################
  # Properties                                                               #
  ############################################################################

  @property
  def tokens(self):
    """Access the tokens contained within this line.

    The caller must not modify the tokens list returned by this method.

    Returns:
      List of tokens in this line.
    """
    return self._tokens

  @property
  def lineno(self):
    """Return the line number of this unwrapped line.

    Returns:
      The line number of the first token in this unwrapped line.
    """
    return self.first.lineno

  @property
  def is_comment(self):
    return self.first.is_comment


def _IsIdNumberStringToken(tok):
  return tok.is_keyword or tok.is_name or tok.is_number or tok.is_string


def _IsUnaryOperator(tok):
  return tok.subtype == format_token.Subtype.UNARY_OPERATOR


def _IsBinaryOperator(tok):
  return tok.subtype == format_token.Subtype.BINARY_OPERATOR


def _SpaceRequiredBetween(left, right):
    """Return True if a space is required between the left and right token."""
    # No space after unary operators
    if _IsUnaryOperator(left):
        return False
    
    # No space before or after dots in attribute access
    if left.value == '.' or right.value == '.':
        return False
    
    # No space before opening brackets after names (function calls, indexing)
    if left.is_name and right.value in '([':
        return False
    
    # No space before closing brackets
    if right.value in ')]}':
        return False
    
    # No space after opening brackets
    if left.value in '([{':
        return False
    
    # No space before commas, semicolons, or colons
    if right.value in ',:;':
        return False
    
    # Binary operators need spaces around them
    if _IsBinaryOperator(left) or _IsBinaryOperator(right):
        return True
    
    # Space needed between keywords, names, numbers, strings
    if (_IsIdNumberStringToken(left) and _IsIdNumberStringToken(right)):
        return True
    
    # Default to no space for other cases
    return False


def _MustBreakBefore(prev_token, cur_token):
  """Return True if a line break is required before the current token."""
  if prev_token.is_comment:
    # Must break if the previous token was a comment.
    return True
  if (_IsSurroundedByBrackets(cur_token) and cur_token.is_string and
      prev_token.is_string):
    # We want consecutive strings to be on separate lines. This is a
    # reasonable assumption, because otherwise they should have written them
    # all on the same line, or with a '+'.
    return True
  return pytree_utils.GetNodeAnnotation(cur_token.node,
                                        pytree_utils.Annotation.MUST_SPLIT,
                                        default=False)


def _CanBreakBefore(prev_token, cur_token):
  """Return True if a line break may occur before the current token."""
  if cur_token.split_penalty >= split_penalty.UNBREAKABLE:
    return False
  if prev_token.value == '@':
    # Don't break right after the beginning of a decorator.
    return False
  if cur_token.value == ':':
    # Don't break before the start of a block of code.
    return False
  if cur_token.value == ',':
    # Don't break before a comma.
    return False
  if prev_token.is_name and cur_token.value == '(':
    # Don't break in the middle of a function definition or call.
    return False
  if prev_token.is_name and cur_token.value == '[':
    # Don't break in the middle of an array dereference.
    return False
  if prev_token.is_name and cur_token.value == '.':
    # Don't break before the '.' in a dotted name.
    return False
  # TODO(morbo): There may be more to add here.
  return True


def _IsSurroundedByBrackets(tok):
  """Return True if the token is surrounded by brackets."""
  paren_count = 0
  brace_count = 0
  sq_bracket_count = 0
  previous_token = tok.previous_token
  while previous_token:
    if previous_token.value == ')':
      paren_count -= 1
    elif previous_token.value == '}':
      brace_count -= 1
    elif previous_token.value == ']':
      sq_bracket_count -= 1

    if previous_token.value == '(':
      if paren_count == 0:
        return True
      paren_count += 1
    elif previous_token.value == '{':
      if brace_count == 0:
        return True
      brace_count += 1
    elif previous_token.value == '[':
      if sq_bracket_count == 0:
        return True
      sq_bracket_count += 1

    previous_token = previous_token.previous_token
  return False


_LOGICAL_OPERATORS = frozenset({'and', 'or'})


def _SplitPenalty(prev_token, cur_token):
  """Return the penalty for breaking the line before the current token."""
  if cur_token.node_split_penalty > 0:
    return cur_token.node_split_penalty

  if style.Get('SPLIT_BEFORE_LOGICAL_OPERATOR'):
    # Prefer to split before 'and' and 'or'.
    if prev_token.value in _LOGICAL_OPERATORS:
      return style.Get('SPLIT_PENALTY_LOGICAL_OPERATOR')
    if cur_token.value in _LOGICAL_OPERATORS:
      return 0
  else:
    # Prefer to split after 'and' and 'or'.
    if prev_token.value in _LOGICAL_OPERATORS:
      return 0
    if cur_token.value in _LOGICAL_OPERATORS:
      return style.Get('SPLIT_PENALTY_LOGICAL_OPERATOR')

  if prev_token.subtype is format_token.Subtype.UNARY_OPERATOR:
    # Try not to break after a unary operator.
    return style.Get('SPLIT_PENALTY_AFTER_UNARY_OPERATOR')
  if prev_token.value == ',':
    # Breaking after a comma is fine, if need be.
    return 0
  if prev_token.value == ':':
    # We would rather not split after a colon.
    return split_penalty.STRONGLY_CONNECTED
  if prev_token.value == '==':
    # We would rather not split after an equality operator.
    return 20
  if prev_token.subtype in {
      format_token.Subtype.VARARGS_STAR, format_token.Subtype.KWARGS_STAR_STAR
  }:
    # Don't split after a varargs * or kwargs **.
    return split_penalty.UNBREAKABLE
  if prev_token.value in pytree_utils.OPENING_BRACKETS:
    # Slightly prefer
    return style.Get('SPLIT_PENALTY_AFTER_OPENING_BRACKET')
  if cur_token.value == ':':
    # Don't split before a colon.
    return split_penalty.UNBREAKABLE
  if cur_token.value == '=':
    # Don't split before an assignment.
    return split_penalty.UNBREAKABLE
  if (prev_token.subtype == format_token.Subtype.DEFAULT_OR_NAMED_ASSIGN or
      cur_token.subtype == format_token.Subtype.DEFAULT_OR_NAMED_ASSIGN):
    # Don't break before or after an default or named assignment.
    return split_penalty.UNBREAKABLE
  if cur_token.value == '==':
    # We would rather not split before an equality operator.
    return split_penalty.STRONGLY_CONNECTED
  return 0
