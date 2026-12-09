//! Ядро сходства кодов для браузера: число общих бит (§2.2.4) SIMD-инструкциями.
//!
//! Коды лежат словами u32. Счёт идёт блоками точек: коды блока (128 точек × слова) и коды всех запросов
//! (десятки килобайт) помещаются в кэш, а каждый байт кодов читается один раз — иначе на каждый запрос
//! пришлось бы читать все точки (замер: 65 × 50 МБ вместо 50 МБ).
//!
//! В WebAssembly SIMD попкорн есть только побайтный (`i8x16.popcnt`): считаем по байтам вектора, расширяем до u16
//! и складываем. Экспорт: similarities(q, q_rows, p, p_count, words, out), out[q * p_count + p].

#![no_std]
#![allow(clippy::missing_safety_doc)]

#[cfg(feature = "simd")]
use core::arch::wasm32::*;

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    loop {}
}

/// Точек в блоке: 128 × 312 слов × 4 Б ≈ 160 КБ — в кэше вместе с кодами запросов.
const BLOCK: usize = 128;

#[no_mangle]
#[cfg(feature = "simd")]
pub unsafe extern "C" fn similarities(
    q: *const u32,
    q_rows: usize,
    p: *const u32,
    p_count: usize,
    words: usize,
    out: *mut u32,
) {
    let full = words & !3; // кратно четырём словам — один вектор
    let mut p0 = 0;
    while p0 < p_count {
        let p1 = core::cmp::min(p0 + BLOCK, p_count);
        for qi in 0..q_rows {
            let query = q.add(qi * words);
            for pi in p0..p1 {
                let point = p.add(pi * words);
                let mut sum = u16x8_splat(0);
                let mut w = 0;
                while w < full {
                    let a = v128_load(query.add(w) as *const v128);
                    let b = v128_load(point.add(w) as *const v128);
                    let bytes = i8x16_popcnt(v128_and(a, b)); // по байту: 0…8 единиц
                    sum = u16x8_add(sum, i16x8_extadd_pairwise_u8x16(bytes));
                    w += 4;
                }
                let lanes = i32x4_extadd_pairwise_u16x8(sum);
                let mut total = (i32x4_extract_lane::<0>(lanes) + i32x4_extract_lane::<1>(lanes))
                    + (i32x4_extract_lane::<2>(lanes) + i32x4_extract_lane::<3>(lanes));
                while w < words {
                    total += (query.add(w).read() & point.add(w).read()).count_ones() as i32;
                    w += 1;
                }
                out.add(qi * p_count + pi).write(total as u32);
            }
        }
        p0 = p1;
    }
}

#[no_mangle]
#[cfg(not(feature = "simd"))]
pub unsafe extern "C" fn similarities(
    q: *const u32,
    q_rows: usize,
    p: *const u32,
    p_count: usize,
    words: usize,
    out: *mut u32,
) {
    let mut p0 = 0;
    while p0 < p_count {
        let p1 = core::cmp::min(p0 + BLOCK, p_count);
        for qi in 0..q_rows {
            let query = q.add(qi * words);
            for pi in p0..p1 {
                let point = p.add(pi * words);
                let mut total: u32 = 0;
                let mut w = 0;
                while w < words {
                    total += (query.add(w).read() & point.add(w).read()).count_ones();
                    w += 1;
                }
                out.add(qi * p_count + pi).write(total);
            }
        }
        p0 = p1;
    }
}
