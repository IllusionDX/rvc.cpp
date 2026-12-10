#include "io/pickle_vm.h"

#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace rvc::io {

PickleValPtr PickleValue::MakeNone() {
  auto v = std::make_shared<PickleValue>();
  v->kind = Kind::None;
  return v;
}
PickleValPtr PickleValue::MakeBool(bool b) {
  auto v = std::make_shared<PickleValue>();
  v->kind = Kind::Bool;
  v->bool_val = b;
  return v;
}
PickleValPtr PickleValue::MakeInt(int64_t i) {
  auto v = std::make_shared<PickleValue>();
  v->kind = Kind::Int;
  v->int_val = i;
  return v;
}
PickleValPtr PickleValue::MakeFloat(double d) {
  auto v = std::make_shared<PickleValue>();
  v->kind = Kind::Float;
  v->float_val = d;
  return v;
}
PickleValPtr PickleValue::MakeString(std::string s) {
  auto v = std::make_shared<PickleValue>();
  v->kind = Kind::String;
  v->str_val = std::move(s);
  return v;
}
PickleValPtr PickleValue::MakeBytes(std::vector<uint8_t> b) {
  auto v = std::make_shared<PickleValue>();
  v->kind = Kind::Bytes;
  v->bytes_val = std::move(b);
  return v;
}
PickleValPtr PickleValue::MakeTuple(std::vector<PickleValPtr> items) {
  auto v = std::make_shared<PickleValue>();
  v->kind = Kind::Tuple;
  v->seq_val = std::move(items);
  return v;
}
PickleValPtr PickleValue::MakeList(std::vector<PickleValPtr> items) {
  auto v = std::make_shared<PickleValue>();
  v->kind = Kind::List;
  v->seq_val = std::move(items);
  return v;
}
PickleValPtr PickleValue::MakeDict() {
  auto v = std::make_shared<PickleValue>();
  v->kind = Kind::Dict;
  return v;
}
PickleValPtr PickleValue::MakeGlobal(std::string mod, std::string nm) {
  auto v = std::make_shared<PickleValue>();
  v->kind = Kind::Global;
  v->module = std::move(mod);
  v->name = std::move(nm);
  return v;
}
PickleValPtr PickleValue::MakePersId(PickleValPtr pid) {
  auto v = std::make_shared<PickleValue>();
  v->kind = Kind::PersId;
  v->args = std::move(pid);
  return v;
}
PickleValPtr PickleValue::MakeReduce(PickleValPtr fn, PickleValPtr a) {
  auto v = std::make_shared<PickleValue>();
  v->kind = Kind::Reduce;
  v->func = std::move(fn);
  v->args = std::move(a);
  return v;
}

const PickleValue* PickleValue::DictGet(const std::string& key) const {
  if (kind != Kind::Dict) return nullptr;
  for (const auto& kv : dict_val) {
    if (kv.first && kv.first->kind == Kind::String && kv.first->str_val == key) {
      return kv.second.get();
    }
  }
  return nullptr;
}

namespace {

uint16_t ReadLE16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}
uint32_t ReadLE32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
uint64_t ReadLE64(const uint8_t* p) {
  return static_cast<uint64_t>(ReadLE32(p)) | (static_cast<uint64_t>(ReadLE32(p + 4)) << 32);
}
double ReadBEFloat64(const uint8_t* p) {
  uint8_t rev[8];
  for (int i = 0; i < 8; ++i) rev[i] = p[7 - i];
  double d = 0.0;
  std::memcpy(&d, rev, sizeof(d));
  return d;
}

}  // namespace

bool PickleVM::Parse(const uint8_t* data, size_t size, PickleValPtr* out, std::string* err) {
  size_t pos = 0;
  std::vector<PickleValPtr> stack;
  std::vector<size_t> marks;
  std::unordered_map<uint32_t, PickleValPtr> memo;

  auto need = [&](size_t n) -> bool {
    if (pos + n > size) {
      if (err) *err = "pickle unexpected EOF";
      return false;
    }
    return true;
  };

  auto read_line = [&](std::string* line) -> bool {
    size_t start = pos;
    while (pos < size && data[pos] != '\n') ++pos;
    if (pos >= size) {
      if (err) *err = "pickle missing newline";
      return false;
    }
    size_t len = pos - start;
    if (len > 0 && data[start + len - 1] == '\r') --len;
    line->assign(reinterpret_cast<const char*>(data + start), len);
    ++pos;  // consume '\n'
    return true;
  };

  auto pop_stack = [&](PickleValPtr* v) -> bool {
    if (stack.empty()) {
      if (err) *err = "pickle stack underflow";
      return false;
    }
    *v = std::move(stack.back());
    stack.pop_back();
    return true;
  };

  auto pop_mark = [&](std::vector<PickleValPtr>* items) -> bool {
    if (marks.empty()) {
      if (err) *err = "pickle mark stack underflow";
      return false;
    }
    const size_t m = marks.back();
    marks.pop_back();
    if (m > stack.size()) {
      if (err) *err = "pickle invalid mark";
      return false;
    }
    items->assign(std::make_move_iterator(stack.begin() + static_cast<ptrdiff_t>(m)),
                  std::make_move_iterator(stack.end()));
    stack.resize(m);
    return true;
  };

  while (pos < size) {
    const uint8_t op = data[pos++];
    switch (op) {
      case 0x80:  // PROTO
        if (!need(1)) return false;
        pos += 1;
        break;

      case 0x95:  // FRAME (proto 4)
        if (!need(8)) return false;
        pos += 8;
        break;

      case '.':  // STOP
        if (stack.empty()) {
          if (err) *err = "pickle STOP with empty stack";
          return false;
        }
        *out = stack.back();
        return true;

      case '(':  // MARK
        marks.push_back(stack.size());
        break;

      case '0':  // POP
        if (!stack.empty()) stack.pop_back();
        break;

      case '1': {  // POP_MARK
        std::vector<PickleValPtr> discard;
        if (!pop_mark(&discard)) return false;
        break;
      }

      case '2':  // DUP
        if (stack.empty()) return false;
        stack.push_back(stack.back());
        break;

      case 'N':  // NONE
        stack.push_back(PickleValue::MakeNone());
        break;

      case 0x88:  // NEWTRUE
        stack.push_back(PickleValue::MakeBool(true));
        break;

      case 0x89:  // NEWFALSE
        stack.push_back(PickleValue::MakeBool(false));
        break;

      case 'K':  // BININT1
        if (!need(1)) return false;
        stack.push_back(PickleValue::MakeInt(data[pos++]));
        break;

      case 'M':  // BININT2
        if (!need(2)) return false;
        stack.push_back(PickleValue::MakeInt(ReadLE16(data + pos)));
        pos += 2;
        break;

      case 'J':  // BININT
        if (!need(4)) return false;
        stack.push_back(PickleValue::MakeInt(static_cast<int32_t>(ReadLE32(data + pos))));
        pos += 4;
        break;

      case 'I': {  // INT (text)
        std::string line;
        if (!read_line(&line)) return false;
        if (line == "01") stack.push_back(PickleValue::MakeBool(true));
        else if (line == "00") stack.push_back(PickleValue::MakeBool(false));
        else stack.push_back(PickleValue::MakeInt(std::strtoll(line.c_str(), nullptr, 10)));
        break;
      }

      case 'L': {  // LONG (text)
        std::string line;
        if (!read_line(&line)) return false;
        if (!line.empty() && line.back() == 'L') line.pop_back();
        stack.push_back(PickleValue::MakeInt(std::strtoll(line.c_str(), nullptr, 10)));
        break;
      }

      case 0x8a: {  // LONG1
        if (!need(1)) return false;
        const uint8_t n = data[pos++];
        if (!need(n)) return false;
        int64_t v = 0;
        for (int i = n - 1; i >= 0; --i) {
          if (i == n - 1 && (data[pos + i] & 0x80u)) v = -1;
          v = (v << 8) | data[pos + i];
        }
        pos += n;
        stack.push_back(PickleValue::MakeInt(v));
        break;
      }

      case 0x8b: {  // LONG4
        if (!need(4)) return false;
        const uint32_t n = ReadLE32(data + pos);
        pos += 4;
        if (!need(n)) return false;
        int64_t v = 0;
        for (int i = static_cast<int>(n) - 1; i >= 0; --i) {
          if (i == static_cast<int>(n) - 1 && (data[pos + i] & 0x80u)) v = -1;
          v = (v << 8) | data[pos + i];
        }
        pos += n;
        stack.push_back(PickleValue::MakeInt(v));
        break;
      }

      case 'G':  // BINFLOAT
        if (!need(8)) return false;
        stack.push_back(PickleValue::MakeFloat(ReadBEFloat64(data + pos)));
        pos += 8;
        break;

      case 0x8c: {  // SHORT_BINUNICODE
        if (!need(1)) return false;
        const size_t n = data[pos++];
        if (!need(n)) return false;
        stack.push_back(PickleValue::MakeString(
            std::string(reinterpret_cast<const char*>(data + pos), n)));
        pos += n;
        break;
      }

      case 'X': {  // BINUNICODE
        if (!need(4)) return false;
        const size_t n = ReadLE32(data + pos);
        pos += 4;
        if (!need(n)) return false;
        stack.push_back(PickleValue::MakeString(
            std::string(reinterpret_cast<const char*>(data + pos), n)));
        pos += n;
        break;
      }

      case 0x8d: {  // BINUNICODE8
        if (!need(8)) return false;
        const size_t n = static_cast<size_t>(ReadLE64(data + pos));
        pos += 8;
        if (!need(n)) return false;
        stack.push_back(PickleValue::MakeString(
            std::string(reinterpret_cast<const char*>(data + pos), n)));
        pos += n;
        break;
      }

      case 'U': {  // SHORT_BINSTRING
        if (!need(1)) return false;
        const size_t n = data[pos++];
        if (!need(n)) return false;
        stack.push_back(PickleValue::MakeString(
            std::string(reinterpret_cast<const char*>(data + pos), n)));
        pos += n;
        break;
      }

      case 'T': {  // BINSTRING
        if (!need(4)) return false;
        const size_t n = ReadLE32(data + pos);
        pos += 4;
        if (!need(n)) return false;
        stack.push_back(PickleValue::MakeString(
            std::string(reinterpret_cast<const char*>(data + pos), n)));
        pos += n;
        break;
      }

      case 'C': {  // SHORT_BINBYTES
        if (!need(1)) return false;
        const size_t n = data[pos++];
        if (!need(n)) return false;
        stack.push_back(PickleValue::MakeBytes(std::vector<uint8_t>(data + pos, data + pos + n)));
        pos += n;
        break;
      }

      case 'B': {  // BINBYTES
        if (!need(4)) return false;
        const size_t n = ReadLE32(data + pos);
        pos += 4;
        if (!need(n)) return false;
        stack.push_back(PickleValue::MakeBytes(std::vector<uint8_t>(data + pos, data + pos + n)));
        pos += n;
        break;
      }

      case 0x8e: {  // BINBYTES8
        if (!need(8)) return false;
        const size_t n = static_cast<size_t>(ReadLE64(data + pos));
        pos += 8;
        if (!need(n)) return false;
        stack.push_back(PickleValue::MakeBytes(std::vector<uint8_t>(data + pos, data + pos + n)));
        pos += n;
        break;
      }

      case ')':  // EMPTY_TUPLE
        stack.push_back(PickleValue::MakeTuple());
        break;

      case 't': {  // TUPLE
        std::vector<PickleValPtr> items;
        if (!pop_mark(&items)) return false;
        stack.push_back(PickleValue::MakeTuple(std::move(items)));
        break;
      }

      case 0x85: {  // TUPLE1
        PickleValPtr a;
        if (!pop_stack(&a)) return false;
        stack.push_back(PickleValue::MakeTuple({std::move(a)}));
        break;
      }

      case 0x86: {  // TUPLE2
        PickleValPtr a, b;
        if (!pop_stack(&b) || !pop_stack(&a)) return false;
        stack.push_back(PickleValue::MakeTuple({std::move(a), std::move(b)}));
        break;
      }

      case 0x87: {  // TUPLE3
        PickleValPtr a, b, c;
        if (!pop_stack(&c) || !pop_stack(&b) || !pop_stack(&a)) return false;
        stack.push_back(PickleValue::MakeTuple({std::move(a), std::move(b), std::move(c)}));
        break;
      }

      case ']':  // EMPTY_LIST
        stack.push_back(PickleValue::MakeList());
        break;

      case 'l': {  // LIST
        std::vector<PickleValPtr> items;
        if (!pop_mark(&items)) return false;
        stack.push_back(PickleValue::MakeList(std::move(items)));
        break;
      }

      case 'a': {  // APPEND
        PickleValPtr item;
        if (!pop_stack(&item) || stack.empty()) return false;
        stack.back()->seq_val.push_back(std::move(item));
        break;
      }

      case 'e': {  // APPENDS
        std::vector<PickleValPtr> items;
        if (!pop_mark(&items) || stack.empty()) return false;
        auto& dst = stack.back()->seq_val;
        dst.insert(dst.end(), std::make_move_iterator(items.begin()),
                   std::make_move_iterator(items.end()));
        break;
      }

      case '}':  // EMPTY_DICT
        stack.push_back(PickleValue::MakeDict());
        break;

      case 'd': {  // DICT
        std::vector<PickleValPtr> items;
        if (!pop_mark(&items)) return false;
        auto dict = PickleValue::MakeDict();
        for (size_t i = 0; i + 1 < items.size(); i += 2) {
          dict->dict_val.emplace_back(std::move(items[i]), std::move(items[i + 1]));
        }
        stack.push_back(std::move(dict));
        break;
      }

      case 's': {  // SETITEM
        PickleValPtr val, key;
        if (!pop_stack(&val) || !pop_stack(&key) || stack.empty()) return false;
        stack.back()->dict_val.emplace_back(std::move(key), std::move(val));
        break;
      }

      case 'u': {  // SETITEMS
        std::vector<PickleValPtr> items;
        if (!pop_mark(&items) || stack.empty()) return false;
        auto& dst = stack.back()->dict_val;
        for (size_t i = 0; i + 1 < items.size(); i += 2) {
          dst.emplace_back(std::move(items[i]), std::move(items[i + 1]));
        }
        break;
      }

      case 'q': {  // BINPUT
        if (!need(1) || stack.empty()) return false;
        memo[data[pos++]] = stack.back();
        break;
      }

      case 'r': {  // LONG_BINPUT
        if (!need(4) || stack.empty()) return false;
        memo[ReadLE32(data + pos)] = stack.back();
        pos += 4;
        break;
      }

      case 0x94: {  // MEMOIZE
        if (stack.empty()) return false;
        const uint32_t id = static_cast<uint32_t>(memo.size());
        memo[id] = stack.back();
        break;
      }

      case 'h': {  // BINGET
        if (!need(1)) return false;
        auto it = memo.find(data[pos++]);
        if (it == memo.end()) {
          if (err) *err = "pickle BINGET missing key";
          return false;
        }
        stack.push_back(it->second);
        break;
      }

      case 'j': {  // LONG_BINGET
        if (!need(4)) return false;
        auto it = memo.find(ReadLE32(data + pos));
        pos += 4;
        if (it == memo.end()) {
          if (err) *err = "pickle LONG_BINGET missing key";
          return false;
        }
        stack.push_back(it->second);
        break;
      }

      case 'c': {  // GLOBAL
        std::string mod, nm;
        if (!read_line(&mod) || !read_line(&nm)) return false;
        stack.push_back(PickleValue::MakeGlobal(std::move(mod), std::move(nm)));
        break;
      }

      case 0x93: {  // STACK_GLOBAL
        PickleValPtr nm, mod;
        if (!pop_stack(&nm) || !pop_stack(&mod)) return false;
        stack.push_back(PickleValue::MakeGlobal(mod->str_val, nm->str_val));
        break;
      }

      case 'R': {  // REDUCE
        PickleValPtr args, fn;
        if (!pop_stack(&args) || !pop_stack(&fn)) return false;
        // Convert collections.OrderedDict() directly into a Dict so SETITEMS works cleanly.
        if (fn->kind == PickleValue::Kind::Global && fn->module == "collections" &&
            fn->name == "OrderedDict") {
          auto d = PickleValue::MakeDict();
          if (args && args->kind == PickleValue::Kind::Tuple && !args->seq_val.empty() &&
              args->seq_val[0]->kind == PickleValue::Kind::List) {
            for (const auto& pair : args->seq_val[0]->seq_val) {
              if (pair && pair->seq_val.size() == 2) {
                d->dict_val.emplace_back(pair->seq_val[0], pair->seq_val[1]);
              }
            }
          }
          stack.push_back(std::move(d));
        } else {
          stack.push_back(PickleValue::MakeReduce(std::move(fn), std::move(args)));
        }
        break;
      }

      case 'b': {  // BUILD
        PickleValPtr state;
        if (!pop_stack(&state) || stack.empty()) return false;
        stack.back()->state = std::move(state);
        break;
      }

      case 0x81: {  // NEWOBJ
        PickleValPtr args, cls;
        if (!pop_stack(&args) || !pop_stack(&cls)) return false;
        stack.push_back(PickleValue::MakeReduce(std::move(cls), std::move(args)));
        break;
      }

      case 0x92: {  // NEWOBJ_EX
        PickleValPtr kwargs, args, cls;
        if (!pop_stack(&kwargs) || !pop_stack(&args) || !pop_stack(&cls)) return false;
        stack.push_back(PickleValue::MakeReduce(std::move(cls), std::move(args)));
        break;
      }

      case 'Q': {  // BINPERSID
        PickleValPtr pid;
        if (!pop_stack(&pid)) return false;
        stack.push_back(PickleValue::MakePersId(std::move(pid)));
        break;
      }

      case 'P': {  // PERSID
        std::string line;
        if (!read_line(&line)) return false;
        stack.push_back(PickleValue::MakePersId(PickleValue::MakeString(std::move(line))));
        break;
      }

      case 0x8f:  // EMPTY_SET
        stack.push_back(PickleValue::MakeList());
        break;

      case 0x90: {  // ADDITEMS
        std::vector<PickleValPtr> items;
        if (!pop_mark(&items) || stack.empty()) return false;
        auto& dst = stack.back()->seq_val;
        dst.insert(dst.end(), std::make_move_iterator(items.begin()),
                   std::make_move_iterator(items.end()));
        break;
      }

      case 0x91: {  // FROZENSET
        std::vector<PickleValPtr> items;
        if (!pop_mark(&items)) return false;
        stack.push_back(PickleValue::MakeTuple(std::move(items)));
        break;
      }

      default: {
        if (err) {
          char buf[64];
          std::snprintf(buf, sizeof(buf), "unsupported pickle opcode 0x%02X at offset %zu", op,
                        pos - 1);
          *err = buf;
        }
        return false;
      }
    }
  }

  if (err) *err = "pickle ended without STOP opcode";
  return false;
}

}  // namespace rvc::io
