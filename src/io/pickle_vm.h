#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace rvc::io {

struct PickleValue;
using PickleValPtr = std::shared_ptr<PickleValue>;

struct PickleValue {
  enum class Kind {
    None,
    Bool,
    Int,
    Float,
    String,
    Bytes,
    Tuple,
    List,
    Dict,
    Global,     // module + name
    PersId,     // persistent_load argument (for PyTorch storage refs)
    Reduce,     // func + args + optional state (from BUILD)
  };

  Kind kind = Kind::None;
  bool bool_val = false;
  int64_t int_val = 0;
  double float_val = 0.0;
  std::string str_val;
  std::vector<uint8_t> bytes_val;
  std::vector<PickleValPtr> seq_val;
  std::vector<std::pair<PickleValPtr, PickleValPtr>> dict_val;

  // For Global
  std::string module;
  std::string name;

  // For PersId / Reduce
  PickleValPtr func;
  PickleValPtr args;
  PickleValPtr state;

  static PickleValPtr MakeNone();
  static PickleValPtr MakeBool(bool v);
  static PickleValPtr MakeInt(int64_t v);
  static PickleValPtr MakeFloat(double v);
  static PickleValPtr MakeString(std::string s);
  static PickleValPtr MakeBytes(std::vector<uint8_t> b);
  static PickleValPtr MakeTuple(std::vector<PickleValPtr> items = {});
  static PickleValPtr MakeList(std::vector<PickleValPtr> items = {});
  static PickleValPtr MakeDict();
  static PickleValPtr MakeGlobal(std::string mod, std::string nm);
  static PickleValPtr MakePersId(PickleValPtr pid);
  static PickleValPtr MakeReduce(PickleValPtr fn, PickleValPtr a);

  const PickleValue* DictGet(const std::string& key) const;
};

// Minimal Pickle VM supporting the protocol 2-4 subset emitted by torch.save.
class PickleVM {
 public:
  bool Parse(const uint8_t* data, size_t size, PickleValPtr* out, std::string* err = nullptr);
};

}  // namespace rvc::io
