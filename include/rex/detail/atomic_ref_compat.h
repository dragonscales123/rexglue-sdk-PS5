#pragma once

/**
 * @file        rex/detail/atomic_ref_compat.h
 * @brief       std::atomic_ref for a libc++ without it (the PS5 payload SDK's libc++ 18).
 *
 * libc++ implements std::atomic_ref from version 19. This covers what the SDK uses, on the
 * compiler's __atomic builtins, the same operations libc++ 19 is built on.
 *
 * @copyright   Copyright (c) 2026 Tom Clay. All rights reserved.
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <atomic>
#include <cstddef>
#include <memory>
#include <type_traits>

#if defined(_LIBCPP_VERSION) && !defined(__cpp_lib_atomic_ref)

// NOLINTNEXTLINE(cert-dcl58-cpp): fills in a standard type the library lacks
namespace std {

template <class T>
struct atomic_ref {
  static_assert(is_trivially_copyable_v<T>, "atomic_ref needs a trivially copyable type");

  static constexpr bool is_always_lock_free = __atomic_always_lock_free(sizeof(T), nullptr);
  static constexpr size_t required_alignment =
      ((sizeof(T) & (sizeof(T) - 1)) == 0 && sizeof(T) <= 16 && sizeof(T) > alignof(T))
          ? sizeof(T)
          : alignof(T);

  explicit atomic_ref(T& object) noexcept : ptr_(addressof(object)) {}
  atomic_ref(const atomic_ref&) noexcept = default;
  atomic_ref& operator=(const atomic_ref&) = delete;

  bool is_lock_free() const noexcept { return __atomic_is_lock_free(sizeof(T), ptr_); }

  void store(T desired, memory_order order = memory_order_seq_cst) const noexcept {
    __atomic_store(ptr_, addressof(desired), Order(order));
  }
  T load(memory_order order = memory_order_seq_cst) const noexcept {
    alignas(T) unsigned char buffer[sizeof(T)];
    T* result = reinterpret_cast<T*>(buffer);
    __atomic_load(ptr_, result, Order(order));
    return *result;
  }
  operator T() const noexcept { return load(); }
  T operator=(T desired) const noexcept {
    store(desired);
    return desired;
  }

  T exchange(T desired, memory_order order = memory_order_seq_cst) const noexcept {
    alignas(T) unsigned char buffer[sizeof(T)];
    T* result = reinterpret_cast<T*>(buffer);
    __atomic_exchange(ptr_, addressof(desired), result, Order(order));
    return *result;
  }

  bool compare_exchange_weak(T& expected, T desired, memory_order success,
                             memory_order failure) const noexcept {
    return __atomic_compare_exchange(ptr_, addressof(expected), addressof(desired), true,
                                     Order(success), Order(failure));
  }
  bool compare_exchange_strong(T& expected, T desired, memory_order success,
                               memory_order failure) const noexcept {
    return __atomic_compare_exchange(ptr_, addressof(expected), addressof(desired), false,
                                     Order(success), Order(failure));
  }
  bool compare_exchange_weak(T& expected, T desired,
                             memory_order order = memory_order_seq_cst) const noexcept {
    return compare_exchange_weak(expected, desired, order, FailureOrder(order));
  }
  bool compare_exchange_strong(T& expected, T desired,
                               memory_order order = memory_order_seq_cst) const noexcept {
    return compare_exchange_strong(expected, desired, order, FailureOrder(order));
  }

  T fetch_add(T arg, memory_order order = memory_order_seq_cst) const noexcept
    requires is_integral_v<T>
  {
    return __atomic_fetch_add(ptr_, arg, Order(order));
  }
  T fetch_sub(T arg, memory_order order = memory_order_seq_cst) const noexcept
    requires is_integral_v<T>
  {
    return __atomic_fetch_sub(ptr_, arg, Order(order));
  }
  T fetch_and(T arg, memory_order order = memory_order_seq_cst) const noexcept
    requires is_integral_v<T>
  {
    return __atomic_fetch_and(ptr_, arg, Order(order));
  }
  T fetch_or(T arg, memory_order order = memory_order_seq_cst) const noexcept
    requires is_integral_v<T>
  {
    return __atomic_fetch_or(ptr_, arg, Order(order));
  }
  T fetch_xor(T arg, memory_order order = memory_order_seq_cst) const noexcept
    requires is_integral_v<T>
  {
    return __atomic_fetch_xor(ptr_, arg, Order(order));
  }

 private:
  static constexpr int Order(memory_order order) noexcept {
    switch (order) {
      case memory_order_relaxed:
        return __ATOMIC_RELAXED;
      case memory_order_consume:
        return __ATOMIC_CONSUME;
      case memory_order_acquire:
        return __ATOMIC_ACQUIRE;
      case memory_order_release:
        return __ATOMIC_RELEASE;
      case memory_order_acq_rel:
        return __ATOMIC_ACQ_REL;
      default:
        return __ATOMIC_SEQ_CST;
    }
  }
  static constexpr memory_order FailureOrder(memory_order order) noexcept {
    return order == memory_order_acq_rel   ? memory_order_acquire
           : order == memory_order_release ? memory_order_relaxed
                                           : order;
  }

  T* ptr_;
};

}  // namespace std

#endif
