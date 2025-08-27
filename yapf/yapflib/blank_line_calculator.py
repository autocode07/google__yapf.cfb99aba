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
"""Calculate the number of blank lines between top-level entities.

Calculates how many blank lines we need between classes, functions, and other
entities at the same level.

  CalculateBlankLines(): the main function exported by this module.

Annotations:
  newlines: The number of newlines required before the node.
"""

from lib2to3 import pytree

from yapf.yapflib import pytree_utils
from yapf.yapflib import pytree_visitor

_NO_BLANK_LINES = 1
_ONE_BLANK_LINE = 2
_TWO_BLANK_LINES = 3

_PYTHON_STATEMENTS = frozenset({
    'simple_stmt', 'small_stmt', 'expr_stmt', 'print_stmt', 'del_stmt',
    'pass_stmt', 'break_stmt', 'continue_stmt', 'return_stmt', 'raise_stmt',
    'yield_stmt', 'import_stmt', 'global_stmt', 'exec_stmt', 'assert_stmt',
    'if_stmt', 'while_stmt', 'for_stmt', 'try_stmt'
})


def CalculateBlankLines(tree):
  """Run the blank line calculator visitor over the tree.

  This modifies the tree in place.

  Arguments:
    tree: the top-level pytree node to annotate with subtypes.
  """
  blank_line_calculator = _BlankLineCalculator()
  blank_line_calculator.Visit(tree)


class _BlankLineCalculator(pytree_visitor.PyTreeVisitor):
    """_BlankLineCalculator - see file-level docstring for a description."""

    def __init__(self):
        """Initialize the blank line calculator."""
        self._previous_entity_is_class_or_func = False

    def Visit_simple_stmt(self, node):
        """Visit a simple statement node."""
        if self._IsTopLevel(node) and self._previous_entity_is_class_or_func:
            self._SetNumNewlines(node, _TWO_BLANK_LINES)
        self._previous_entity_is_class_or_func = False
        self.DefaultNodeVisit(node)

    def Visit_decorator(self, node):
        """Visit a decorator node."""
        if self._IsTopLevel(node) and self._previous_entity_is_class_or_func:
            self._SetNumNewlines(node, _TWO_BLANK_LINES)
        # Don't reset _previous_entity_is_class_or_func here since decorators
        # are typically followed by class/function definitions
        self.DefaultNodeVisit(node)

    def Visit_classdef(self, node):
        """Visit a class definition node."""
        if self._IsTopLevel(node):
            if self._previous_entity_is_class_or_func:
                self._SetNumNewlines(node, _TWO_BLANK_LINES)
            self._previous_entity_is_class_or_func = True
        else:
            # Inside a class, use one blank line
            if self._previous_entity_is_class_or_func:
                self._SetNumNewlines(node, _ONE_BLANK_LINE)
            self._previous_entity_is_class_or_func = True
        
        self._SetBlankLinesBetweenCommentAndClassFunc(node)
        self.DefaultNodeVisit(node)

    def Visit_funcdef(self, node):
        """Visit a function definition node."""
        if self._IsTopLevel(node):
            if self._previous_entity_is_class_or_func:
                self._SetNumNewlines(node, _TWO_BLANK_LINES)
            self._previous_entity_is_class_or_func = True
        else:
            # Inside a class, use one blank line
            if self._previous_entity_is_class_or_func:
                self._SetNumNewlines(node, _ONE_BLANK_LINE)
            self._previous_entity_is_class_or_func = True
            
        self._SetBlankLinesBetweenCommentAndClassFunc(node)
        self.DefaultNodeVisit(node)

    def DefaultNodeVisit(self, node):
        """Override the default visitor for Node.

    This will set the blank lines required if the last entity was a class or
    function.

    Arguments:
      node: (pytree.Node) The node to visit.
    """
        # Continue visiting children
        for child in node.children:
            self.Visit(child)

    def _SetBlankLinesBetweenCommentAndClassFunc(self, node):
        """Set the number of blanks between a comment and class or func definition.

    Class and function definitions have leading comments as children of the
    classdef and functdef nodes.

    Arguments:
      node: (pytree.Node) The classdef or funcdef node.

    Returns:
      The index of the first child past the comment nodes.
    """
        first_non_comment_index = 0
        for i, child in enumerate(node.children):
            if (hasattr(child, 'type') and child.type == token.COMMENT) or \
               (hasattr(child, 'value') and child.value.strip().startswith('#')):
                # This is a comment, ensure it has appropriate spacing
                if i > 0:  # Not the first child
                    self._SetNumNewlines(child, _ONE_BLANK_LINE)
                first_non_comment_index = i + 1
            else:
                break
        return first_non_comment_index

    def _GetNumNewlines(self, node):
        """Get the number of newlines that should precede this node."""
        first_leaf = _GetFirstChildLeaf(node)
        if hasattr(first_leaf, 'newlines'):
            return first_leaf.newlines
        return _NO_BLANK_LINES

    def _SetNumNewlines(self, node, num_newlines):
        """Set the number of newlines that should precede this node."""
        first_leaf = _GetFirstChildLeaf(node)
        first_leaf.newlines = num_newlines

    def _IsTopLevel(self, node):
        """Check if a node is at the top level (not nested in a class or function)."""
        current = node.parent
        while current:
            if hasattr(current, 'type') and current.type in ('classdef', 'funcdef'):
                return False
            current = current.parent
        return True


def _GetFirstChildLeaf(node):
  if isinstance(node, pytree.Leaf):
    return node
  return _GetFirstChildLeaf(node.children[0])
