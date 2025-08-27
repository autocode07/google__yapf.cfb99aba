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
"""Subtype assigner for lib2to3 trees.

This module assigns extra type information to the lib2to3 trees. This
information is more specific than whether something is an operator or an
identifier. For instance, it can specify if a node in the tree is part of a
subscript.

  AssignSubtypes(): the main function exported by this module.

Annotations:
  subtype: The subtype of a pytree token. See 'format_token' module for a list
      of subtypes.
"""

from lib2to3 import pytree

from yapf.yapflib import format_token
from yapf.yapflib import pytree_utils
from yapf.yapflib import pytree_visitor


def AssignSubtypes(tree):
  """Run the subtype assigner visitor over the tree, modifying it in place.

  Arguments:
    tree: the top-level pytree node to annotate with subtypes.
  """
  subtype_assigner = _SubtypeAssigner()
  subtype_assigner.Visit(tree)

# Map tokens in argument lists to their respective subtype.
_ARGLIST_TOKEN_TO_SUBTYPE = {
    '=': format_token.Subtype.DEFAULT_OR_NAMED_ASSIGN,
    '*': format_token.Subtype.VARARGS_STAR,
    '**': format_token.Subtype.KWARGS_STAR_STAR,
}


class _SubtypeAssigner(pytree_visitor.PyTreeVisitor):
    """_SubtypeAssigner - see file-level docstring for detailed description.

  The subtype is added as an annotation to the pytree token.
  """

    def Visit_dictsetmaker(self, node):
        """Visit a dictionary/set maker node."""
        # Mark colons in dictionary literals
        for child in node.children:
            if pytree_utils.NodeName(child) == 'token' and child.value == ':':
                self._SetTokenSubtype(child, format_token.Subtype.DICTIONARY_COLON)

    def Visit_expr_stmt(self, node):
        """Visit an expression statement (assignment)."""
        # Mark assignment operators
        for child in node.children:
            if pytree_utils.NodeName(child) == 'token' and child.value in ('=', '+=', '-=', '*=', '/=', '//=', '%=', '**=', '&=', '|=', '^=', '>>=', '<<='):
                self._SetTokenSubtype(child, format_token.Subtype.ASSIGN_OPERATOR)

    def Visit_or_test(self, node):
        """Visit a logical OR test."""
        for child in node.children:
            if pytree_utils.NodeName(child) == 'token' and child.value == 'or':
                self._SetTokenSubtype(child, format_token.Subtype.BINARY_OP)

    def Visit_and_test(self, node):
        """Visit a logical AND test."""
        for child in node.children:
            if pytree_utils.NodeName(child) == 'token' and child.value == 'and':
                self._SetTokenSubtype(child, format_token.Subtype.BINARY_OP)

    def Visit_not_test(self, node):
        """Visit a logical NOT test."""
        for child in node.children:
            if pytree_utils.NodeName(child) == 'token' and child.value == 'not':
                self._SetTokenSubtype(child, format_token.Subtype.UNARY_OP)

    def Visit_comparison(self, node):
        """Visit a comparison expression."""
        for child in node.children:
            if pytree_utils.NodeName(child) == 'token' and child.value in ('==', '!=', '<', '>', '<=', '>=', 'is', 'in', 'not'):
                self._SetTokenSubtype(child, format_token.Subtype.BINARY_OP)

    def Visit_star_expr(self, node):
        """Visit a starred expression."""
        self._SetFirstLeafTokenSubtype(node, format_token.Subtype.VARARGS_STAR)

    def Visit_expr(self, node):
        """Visit a bitwise OR expression."""
        for child in node.children:
            if pytree_utils.NodeName(child) == 'token' and child.value == '|':
                self._SetTokenSubtype(child, format_token.Subtype.BINARY_OP)

    def Visit_xor_expr(self, node):
        """Visit a bitwise XOR expression."""
        for child in node.children:
            if pytree_utils.NodeName(child) == 'token' and child.value == '^':
                self._SetTokenSubtype(child, format_token.Subtype.BINARY_OP)

    def Visit_and_expr(self, node):
        """Visit a bitwise AND expression."""
        for child in node.children:
            if pytree_utils.NodeName(child) == 'token' and child.value == '&':
                self._SetTokenSubtype(child, format_token.Subtype.BINARY_OP)

    def Visit_shift_expr(self, node):
        """Visit a bit shift expression."""
        for child in node.children:
            if pytree_utils.NodeName(child) == 'token' and child.value in ('<<', '>>'):
                self._SetTokenSubtype(child, format_token.Subtype.BINARY_OP)

    def Visit_arith_expr(self, node):
        """Visit an arithmetic expression (+ or -)."""
        for child in node.children:
            if pytree_utils.NodeName(child) == 'token' and child.value in ('+', '-'):
                self._SetTokenSubtype(child, format_token.Subtype.BINARY_OP)

    def Visit_term(self, node):
        """Visit a term expression (*, /, //, %)."""
        for child in node.children:
            if pytree_utils.NodeName(child) == 'token' and child.value in ('*', '/', '//', '%'):
                self._SetTokenSubtype(child, format_token.Subtype.BINARY_OP)

    def Visit_factor(self, node):
        """Visit a factor expression (unary operators)."""
        for child in node.children:
            if pytree_utils.NodeName(child) == 'token' and child.value in ('+', '-', '~'):
                self._SetTokenSubtype(child, format_token.Subtype.UNARY_OP)

    def Visit_power(self, node):
        """Visit a power expression (**)."""
        for child in node.children:
            if pytree_utils.NodeName(child) == 'token' and child.value == '**':
                self._SetTokenSubtype(child, format_token.Subtype.BINARY_OP)

    def Visit_subscript(self, node):
        """Visit a subscript expression."""
        # Mark opening bracket
        first_leaf = pytree_utils.FirstLeafOfNodeByColumn(node)
        if first_leaf and first_leaf.value == '[':
            self._SetTokenSubtype(first_leaf, format_token.Subtype.SUBSCRIPT_BRACKET)
        
        # Mark closing bracket
        last_leaf = pytree_utils.LastLeafOfNodeByColumn(node)
        if last_leaf and last_leaf.value == ']':
            self._SetTokenSubtype(last_leaf, format_token.Subtype.SUBSCRIPT_BRACKET)

    def Visit_sliceop(self, node):
        """Visit a slice operation."""
        for child in node.children:
            if pytree_utils.NodeName(child) == 'token' and child.value == ':':
                self._SetTokenSubtype(child, format_token.Subtype.SUBSCRIPT_COLON)

    def Visit_argument(self, node):
        """Visit a function argument."""
        for child in node.children:
            if pytree_utils.NodeName(child) == 'token' and child.value == '=':
                self._SetTokenSubtype(child, format_token.Subtype.DEFAULT_OR_NAMED_ASSIGN)

    def Visit_arglist(self, node):
        """Visit a function argument list."""
        self._ProcessArgLists(node)

    def Visit_typedargslist(self, node):
        """Visit a typed argument list."""
        self._ProcessArgLists(node)

    def Visit_varargslist(self, node):
        """Visit a variable argument list."""
        self._ProcessArgLists(node)

    def _ProcessArgLists(self, node):
        """Common method for processing argument lists."""
        for child in node.children:
            if pytree_utils.NodeName(child) == 'token' and child.value in _ARGLIST_TOKEN_TO_SUBTYPE:
                self._SetTokenSubtype(child, _ARGLIST_TOKEN_TO_SUBTYPE[child.value])

    def _SetTokenSubtype(self, node, subtype):
        """Set the token's subtype only if it's not already set."""
        if pytree_utils.NodeName(node) == 'token':
            if not hasattr(node, 'subtype') or node.subtype is None:
                node.subtype = subtype

    def _SetFirstLeafTokenSubtype(self, node, subtype):
        """Set the first leaf token's subtypes."""
        first_leaf = pytree_utils.FirstLeafOfNodeByColumn(node)
        if first_leaf:
            self._SetTokenSubtype(first_leaf, subtype)
