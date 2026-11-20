"""
FP8 [1,5,2] Floating-Point Software Model (Bias = 15, Flush-to-Zero)

Bit Layout (8 bits total):
  [7]   Sign (S)     : 1 bit  (0 = positive, 1 = negative)
  [6:2] Exponent (E) : 5 bits (biased by 15; range 0..31)
  [1:0] Fraction (F) : 2 bits (implicit leading 1 for normal numbers)

Special Cases & Value Mapping:
  E = 0,  F = any  -> +/- 0.0 (no subnormals; canonical zero has F = 0)
  E = 31, F = 0    -> +/- Infinity
  E = 31, F != 0   -> NaN (canonical NaN has S = 0, F = 1)
  1 <= E <= 30     -> (-1)^S * (1 + F/4) * 2^(E - 15)  [range: 2^-14 .. 57344]
"""

import math


class FP8_152:
    """Software model for FP8 [1,5,2] with bias 15 and IEEE-style special cases."""
    BIAS = 15

    # Bit-field constants for special encodings
    EXP_ZERO = 0
    EXP_SPECIAL = 31
    FRAC_INF = 0
    FRAC_NAN = 1

    def __init__(self, sign: int = 0, exp: int = 0, frac: int = 0):
        # Enforce exact hardware register bit widths
        self.sign = sign & 0x01
        self.exp = exp & 0x1F
        self.frac = frac & 0x03

    # --- Special-case constructors ---
    @classmethod
    def zero(cls, sign: int = 0) -> 'FP8_152':
        return cls(sign, cls.EXP_ZERO, 0)

    @classmethod
    def inf(cls, sign: int = 0) -> 'FP8_152':
        return cls(sign, cls.EXP_SPECIAL, cls.FRAC_INF)

    @classmethod
    def nan(cls) -> 'FP8_152':
        return cls(0, cls.EXP_SPECIAL, cls.FRAC_NAN)

    # --- Special-case checks ---
    def is_zero(self) -> bool:
        return self.exp == self.EXP_ZERO

    def is_inf(self) -> bool:
        return self.exp == self.EXP_SPECIAL and self.frac == self.FRAC_INF

    def is_nan(self) -> bool:
        return self.exp == self.EXP_SPECIAL and self.frac != self.FRAC_INF

    @classmethod
    def from_float(cls, val: float) -> 'FP8_152':
        """Encodes a standard Python float into FP8 [1,5,2] (no subnormals)."""
        # 1. Handle NaN explicitly
        if math.isnan(val):
            return cls.nan()

        # 2. Extract sign (preserving -0.0) and handle Infinity
        sign = 1 if math.copysign(1.0, val) < 0 else 0
        if math.isinf(val):
            return cls.inf(sign)

        abs_val = abs(val)

        # 3. Handle Zero explicitly
        if abs_val == 0.0:
            return cls.zero(sign)

        # 4. Extract exponent and normalised fraction in [1.0, 2.0)
        m, e = math.frexp(abs_val)
        m *= 2.0
        e -= 1
        biased_exp = e + cls.BIAS

        # 5. Underflow -> Flush-to-Zero (no subnormals)
        if biased_exp <= cls.EXP_ZERO:
            return cls.zero(sign)

        # 6. Overflow -> +/- Infinity
        if biased_exp >= cls.EXP_SPECIAL:
            return cls.inf(sign)

        # 7. Normal numbers (1 <= biased_exp <= 30)
        m -= 1.0
        frac_bits = int(m * 4.0 + 0.5)  # Round to nearest

        if frac_bits >= 4:
            biased_exp += 1
            frac_bits = 0
            if biased_exp >= cls.EXP_SPECIAL:
                return cls.inf(sign)

        return cls(sign, biased_exp, frac_bits)

    def to_float(self) -> float:
        """Decodes the FP8 fields back into a standard Python float."""
        if self.is_zero():
            return -0.0 if self.sign else 0.0
        if self.is_inf():
            return float('-inf') if self.sign else float('inf')
        if self.is_nan():
            return float('nan')

        # Normal number: (-1)^S * (1 + F/4) * 2^(E - Bias)
        val = (1.0 + (self.frac / 4.0)) * (2.0 ** (self.exp - self.BIAS))
        return -val if self.sign else val

    def to_bits(self) -> int:
        """Packs the fields into a single 8-bit integer."""
        return (self.sign << 7) | (self.exp << 2) | self.frac

    @classmethod
    def from_bits(cls, bits: int) -> 'FP8_152':
        """Unpacks a single 8-bit integer into the FP8 fields."""
        return cls(
            sign=(bits >> 7) & 0x01,
            exp=(bits >> 2) & 0x1F,
            frac=bits & 0x03
        )

    def add(self, other: 'FP8_152') -> 'FP8_152':
        """Adds two FP8_152 numbers with special-case and FTZ handling."""
        # 0a. NaN propagation
        if self.is_nan() or other.is_nan():
            return self.nan()

        # 0b. Infinity handling (+inf + -inf = NaN; otherwise preserves inf)
        if self.is_inf() and other.is_inf():
            if self.sign != other.sign:
                return self.nan()
            return self.inf(self.sign)
        if self.is_inf():
            return self.inf(self.sign)
        if other.is_inf():
            return self.inf(other.sign)

        # 0c. Zero operand bypass
        if self.is_zero() and other.is_zero():
            return self.zero(self.sign & other.sign)
        if self.is_zero():
            return FP8_152(other.sign, other.exp, other.frac)
        if other.is_zero():
            return FP8_152(self.sign, self.exp, self.frac)

        # 1. Align exponents and prepend the implicit leading 1 (bit 2, value 4)
        exp_a = self.exp
        exp_b = other.exp
        target_exp = max(exp_a, exp_b)

        # Shift left by 4 bits for guard/round precision (implicit 1 -> bit 6, value 64)
        frac_a = (self.frac | 0x04) << 4
        frac_b = (other.frac | 0x04) << 4

        # 2. Shift the fraction of the smaller exponent right
        if exp_a > exp_b:
            frac_b >>= (exp_a - exp_b)
        elif exp_b > exp_a:
            frac_a >>= (exp_b - exp_a)

        # 3. Add or subtract signed fractions
        signed_a = -frac_a if self.sign else frac_a
        signed_b = -frac_b if other.sign else frac_b

        sum_frac = signed_a + signed_b
        result_sign = 1 if sum_frac < 0 else 0
        sum_frac = abs(sum_frac)

        # Exact cancellation yields +0.0
        if sum_frac == 0:
            return self.zero(0)

        # 4. Normalise the result
        if sum_frac >= 128:
            sum_frac >>= 1
            target_exp += 1

        while sum_frac < 64:
            sum_frac <<= 1
            target_exp -= 1

        # 5. Round to nearest (bit 3 is half-LSB; adding 8 rounds to nearest)
        sum_frac += 8
        if sum_frac >= 128:
            sum_frac >>= 1
            target_exp += 1

        # Remove internal precision bits
        sum_frac >>= 4

        # Underflow -> Flush-to-Zero; Overflow -> +/- Infinity
        if target_exp <= self.EXP_ZERO:
            return self.zero(result_sign)
        if target_exp >= self.EXP_SPECIAL:
            return self.inf(result_sign)

        return FP8_152(result_sign, target_exp, sum_frac & 0x03)

    def mul(self, other: 'FP8_152') -> 'FP8_152':
        """Multiplies two FP8_152 numbers using the lecture's processing scheme."""
        # 1. Compute the sign (XOR of the two input signs)
        result_sign = self.sign ^ other.sign

        # 0a. NaN propagation
        if self.is_nan() or other.is_nan():
            return self.nan()

        # 0b. Indeterminate form: 0 * inf = NaN
        if (self.is_zero() and other.is_inf()) or (self.is_inf() and other.is_zero()):
            return self.nan()

        # 0c. Infinity propagation: inf * non-zero = +/- inf
        if self.is_inf() or other.is_inf():
            return self.inf(result_sign)

        # 0d. Zero operand bypass: 0 * finite = +/- 0.0
        if self.is_zero() or other.is_zero():
            return self.zero(result_sign)

        # 2. Add the two exponents (subtracting bias E0 once)
        target_exp = self.exp + other.exp - self.BIAS

        # 3. Multiply fractions (fixed-point, including implicit leading 1 at bit 2)
        # Each 3-bit mantissa is scaled by 4 (2^2); 6-bit product is scaled by 16 (2^4)
        frac_a = self.frac | 0x04
        frac_b = other.frac | 0x04
        prod_frac = frac_a * frac_b

        # 4. Normalise the result
        # Inputs in [1.0, 1.75] produce values in [1.0, 3.0625] (16..49).
        # If product >= 2.0 (prod_frac >= 32), shift right and increment exponent.
        if prod_frac >= 32:
            prod_frac >>= 1
            target_exp += 1

        # 5. Round to nearest (bit 1 is half-LSB; adding 2 rounds to nearest)
        prod_frac += 2
        if prod_frac >= 32:
            prod_frac >>= 1
            target_exp += 1

        # Strip the 2 extra fractional bits to leave the 2-bit FP8 fraction
        prod_frac >>= 2

        # Underflow -> Flush-to-Zero; Overflow -> +/- Infinity
        if target_exp <= self.EXP_ZERO:
            return self.zero(result_sign)
        if target_exp >= self.EXP_SPECIAL:
            return self.inf(result_sign)

        return FP8_152(result_sign, target_exp, prod_frac & 0x03)
# END class


def parse_fp8_binary(raw: str) -> FP8_152:
    """Parses an 8-bit binary string (accepting optional 0b prefix, spaces, or underscores)."""
    cleaned = raw.strip().lower().removeprefix("0b").replace("_", "").replace(" ", "")
    if len(cleaned) != 8 or any(ch not in ("0", "1") for ch in cleaned):
        raise ValueError("Invalid input: enter exactly 8 binary digits (e.g. 00111110 or 0 01111 10).")
    return FP8_152.from_bits(int(cleaned, 2))


def print_fp8_details(fp8: FP8_152, show_decimal: bool = True) -> None:
    """Prints the binary breakdown, hex value, individual fields, and optional decimal value."""
    bits = fp8.to_bits()

    if fp8.is_zero():
        exp_desc = f"{fp8.exp} (Zero)"
        frac_desc = f"0.0 (raw bits: {fp8.frac} / 0b{fp8.frac:02b})"
    elif fp8.is_inf():
        exp_desc = f"{fp8.exp} (Infinity)"
        frac_desc = f"N/A (raw bits: {fp8.frac} / 0b{fp8.frac:02b})"
    elif fp8.is_nan():
        exp_desc = f"{fp8.exp} (NaN)"
        frac_desc = f"N/A (raw bits: {fp8.frac} / 0b{fp8.frac:02b})"
    else:
        exp_desc = f"{fp8.exp} (unbiased: {fp8.exp - FP8_152.BIAS})"
        frac_desc = f"{fp8.frac / 4.0} (raw bits: {fp8.frac} / 0b{fp8.frac:02b})"

    print(f"  8-bit Binary : 0b{bits:08b}  [{fp8.sign} | {fp8.exp:05b} | {fp8.frac:02b}]")
    print(f"  Raw Hex      : 0x{bits:02X}")
    print(f"  Sign         : {fp8.sign} ({'-' if fp8.sign else '+'})")
    print(f"  Exponent     : {exp_desc}")
    print(f"  Fraction     : {frac_desc}")
    if show_decimal:
        print(f"  Decimal      : {fp8.to_float()}")


def full_conversion_check() -> None:
    """Exhaustively verifies all 256 8-bit patterns round-trip cleanly."""
    print("\nRunning exhaustive decode/encode sweep...")
    error_count = 0

    for bits in range(256):
        fp8_num = FP8_152.from_bits(bits)
        decoded_float = fp8_num.to_float()
        re_encoded = FP8_152.from_float(decoded_float)

        # Non-canonical zeros (exp == 0, frac != 0) collapse to canonical zero (frac == 0)
        if fp8_num.is_zero():
            if not (re_encoded.is_zero() and re_encoded.sign == fp8_num.sign and re_encoded.frac == 0):
                print(f"Zero mismatch at bits 0x{bits:02X}")
                error_count += 1
            continue

        # Any NaN payload (exp == 31, frac != 0) collapses to canonical NaN
        if fp8_num.is_nan():
            if not re_encoded.is_nan():
                print(f"NaN mismatch at bits 0x{bits:02X}")
                error_count += 1
            continue

        # All normal numbers and +/- inf must round-trip identically
        if fp8_num.to_bits() != re_encoded.to_bits():
            print(f"Mismatch at bits 0x{bits:02X}: decoded to {decoded_float}, re-encoded to 0x{re_encoded.to_bits():02X}")
            error_count += 1

    print(f"Sweep complete. Found {error_count} round-trip errors.")


def run_decimal_binary_op(op_name: str, op_fn) -> None:
    """Prompts for two decimals, aligns operand output columns, and runs op_fn."""
    dec_a = float(input("Enter first decimal value : ").strip())
    dec_b = float(input("Enter second decimal value: ").strip())
    fp8_a = FP8_152.from_float(dec_a)
    fp8_b = FP8_152.from_float(dec_b)
    result = op_fn(fp8_a, fp8_b)

    label_a = f"Operand A ({dec_a} -> {fp8_a.to_float()})"
    label_b = f"Operand B ({dec_b} -> {fp8_b.to_float()})"
    pad = max(len(label_a), len(label_b))

    print(f"\n{label_a:<{pad}} : 0b{fp8_a.to_bits():08b} (0x{fp8_a.to_bits():02X})")
    print(f"{label_b:<{pad}} : 0b{fp8_b.to_bits():08b} (0x{fp8_b.to_bits():02X})")
    print(f"Result ({op_name}):")
    print_fp8_details(result, show_decimal=True)


def run_binary_binary_op(op_name: str, op_fn) -> None:
    """Prompts for two 8-bit FP8 strings and runs op_fn."""
    fp8_a = parse_fp8_binary(input("Enter first 8-bit FP8 binary : "))
    fp8_b = parse_fp8_binary(input("Enter second 8-bit FP8 binary: "))
    result = op_fn(fp8_a, fp8_b)

    print(f"\nOperand A : 0b{fp8_a.to_bits():08b} (0x{fp8_a.to_bits():02X}) -> {fp8_a.to_float()}")
    print(f"Operand B : 0b{fp8_b.to_bits():08b} (0x{fp8_b.to_bits():02X}) -> {fp8_b.to_float()}")
    print(f"Result ({op_name}):")
    print_fp8_details(result, show_decimal=True)


def main() -> None:
    while True:
        print("\n=== FP8 [1,5,2] Interactive Test Menu ===")
        print("1. Convert decimal to FP8")
        print("2. Convert FP8 binary to decimal")
        print("3. Add two numbers (decimal input)")
        print("4. Add two numbers (FP8 binary input)")
        print("5. Multiply two numbers (decimal input)")
        print("6. Multiply two numbers (FP8 binary input)")
        print("7. Run exhaustive 256-value conversion sweep")
        print("0. Exit")

        choice = input("Select an option: ").strip()

        try:
            if choice == "1":
                dec_val = float(input("Enter decimal value (e.g. 1.5, -0.75, inf, nan): ").strip())
                fp8_val = FP8_152.from_float(dec_val)
                print(f"\nEncoded {dec_val} -> FP8 (actual stored value: {fp8_val.to_float()}):")
                print_fp8_details(fp8_val, show_decimal=False)

            elif choice == "2":
                bin_str = input("Enter 8-bit FP8 binary (e.g. 00111110 or 0 01111 10): ")
                fp8_val = parse_fp8_binary(bin_str)
                print(f"\nDecoded Decimal Value: {fp8_val.to_float()}")
                print_fp8_details(fp8_val, show_decimal=False)

            elif choice == "3":
                run_decimal_binary_op("Addition", lambda a, b: a.add(b))

            elif choice == "4":
                run_binary_binary_op("Addition", lambda a, b: a.add(b))

            elif choice == "5":
                run_decimal_binary_op("Multiplication", lambda a, b: a.mul(b))

            elif choice == "6":
                run_binary_binary_op("Multiplication", lambda a, b: a.mul(b))

            elif choice == "7":
                full_conversion_check()

            elif choice == "0":
                print("Exiting.")
                break

            else:
                print("Invalid option. Please choose 0-7.")

        except ValueError as err:
            print(f"Input error: {err}")


if __name__ == "__main__":
    main()