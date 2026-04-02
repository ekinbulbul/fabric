"""
DXF dosyasından TEXT/MTEXT entity'lerini silip,
blok referanslarını (INSERT) çözerek kalan geometrik şekilleri PNG olarak kaydeder.
Canvas boyutu gerçek geometri extent'ine göre otomatik hesaplanır.
"""

import math
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Arc as MplArc


# ─── DXF PARSER ───

def read_dxf_pairs(filepath):
    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        lines = f.readlines()
    lines = [l.strip() for l in lines]
    result = []
    i = 0
    while i < len(lines) - 1:
        try:
            code = int(lines[i].strip())
        except ValueError:
            i += 1
            continue
        value = lines[i + 1].strip()
        result.append((code, value))
        i += 2
    return result


def get_val(data, code, default=None, as_float=True):
    for c, v in data:
        if c == code:
            if as_float:
                try:
                    return float(v)
                except ValueError:
                    return default
            return v
    return default


def get_all_vals(data, code, as_float=True):
    results = []
    for c, v in data:
        if c == code:
            if as_float:
                try:
                    results.append(float(v))
                except ValueError:
                    pass
            else:
                results.append(v)
    return results


def extract_section_entities(pairs, section_name):
    entities = []
    in_section = False
    found_section = False
    current = None
    for code, value in pairs:
        if code == 0 and value == 'SECTION':
            found_section = True
            continue
        if found_section and code == 2 and value == section_name:
            in_section = True
            found_section = False
            continue
        if code == 0 and value == 'ENDSEC' and in_section:
            if current:
                entities.append(current)
            break
        if not in_section:
            if code != 0:
                found_section = False
            continue
        if code == 0:
            if current:
                entities.append(current)
            current = {'type': value, 'data': []}
        elif current is not None:
            current['data'].append((code, value))
    return entities


def parse_blocks(pairs):
    blocks = {}
    in_blocks = False
    found_section = False
    current_block_name = None
    current_entity = None
    block_entities = []

    for code, value in pairs:
        if code == 0 and value == 'SECTION':
            found_section = True
            continue
        if found_section and code == 2 and value == 'BLOCKS':
            in_blocks = True
            found_section = False
            continue
        if code == 0 and value == 'ENDSEC' and in_blocks:
            break
        if not in_blocks:
            if code != 0:
                found_section = False
            continue

        if code == 0 and value == 'BLOCK':
            current_block_name = None
            block_entities = []
            current_entity = None
        elif code == 2 and current_block_name is None and current_entity is None:
            current_block_name = value
        elif code == 0 and value == 'ENDBLK':
            if current_entity:
                block_entities.append(current_entity)
            if current_block_name:
                blocks[current_block_name] = block_entities
            current_block_name = None
            current_entity = None
            block_entities = []
        elif code == 0:
            if current_entity:
                block_entities.append(current_entity)
            current_entity = {'type': value, 'data': []}
        elif current_entity is not None:
            current_entity['data'].append((code, value))

    return blocks


# ─── TRANSFORM ───

def transform_point(x, y, tx, ty, sx, sy, rot):
    s_x = x * sx
    s_y = y * sy
    rad = math.radians(rot)
    r_x = s_x * math.cos(rad) - s_y * math.sin(rad)
    r_y = s_x * math.sin(rad) + s_y * math.cos(rad)
    return r_x + tx, r_y + ty


# ─── BOUNDING BOX HESAPLAMA ───

TEXT_TYPES = {'TEXT', 'MTEXT', 'ATTRIB', 'ATTDEF'}


def collect_all_points(entities, blocks, tx=0, ty=0, sx=1, sy=1, rot=0, depth=0):
    """Tüm geometrik entity'lerin transform edilmiş noktalarını topla."""
    if depth > 10:
        return [], []
    all_x, all_y = [], []

    for entity in entities:
        etype = entity['type']
        d = entity['data']

        if etype in TEXT_TYPES:
            continue

        if etype == 'INSERT':
            block_name = get_val(d, 2, '', as_float=False)
            ins_x = get_val(d, 10, 0)
            ins_y = get_val(d, 20, 0)
            ins_sx = get_val(d, 41, 1)
            ins_sy = get_val(d, 42, 1)
            ins_rot = get_val(d, 50, 0)

            new_sx = sx * ins_sx
            new_sy = sy * ins_sy
            rad = math.radians(rot)
            rx = ins_x * sx * math.cos(rad) - ins_y * sy * math.sin(rad)
            ry = ins_x * sx * math.sin(rad) + ins_y * sy * math.cos(rad)
            new_tx = tx + rx
            new_ty = ty + ry
            new_rot = rot + ins_rot

            if block_name in blocks:
                bx, by = collect_all_points(blocks[block_name], blocks,
                                            new_tx, new_ty, new_sx, new_sy, new_rot,
                                            depth + 1)
                all_x.extend(bx)
                all_y.extend(by)
            continue

        # Geometrik entity noktalarını topla
        if etype in ('LINE',):
            pts_x = [get_val(d, 10, 0), get_val(d, 11, 0)]
            pts_y = [get_val(d, 20, 0), get_val(d, 21, 0)]
        elif etype in ('LWPOLYLINE', 'POLYLINE', 'SPLINE'):
            pts_x = get_all_vals(d, 10)
            pts_y = get_all_vals(d, 20)
        elif etype in ('CIRCLE', 'ARC', 'POINT'):
            pts_x = [get_val(d, 10, 0)]
            pts_y = [get_val(d, 20, 0)]
        else:
            continue

        for x, y in zip(pts_x, pts_y):
            px, py = transform_point(x, y, tx, ty, sx, sy, rot)
            all_x.append(px)
            all_y.append(py)

    return all_x, all_y


# ─── ENTITY ÇİZİCİLER ───

def draw_line(ax, data, tx, ty, sx, sy, rot):
    x1 = get_val(data, 10, 0)
    y1 = get_val(data, 20, 0)
    x2 = get_val(data, 11, 0)
    y2 = get_val(data, 21, 0)
    x1, y1 = transform_point(x1, y1, tx, ty, sx, sy, rot)
    x2, y2 = transform_point(x2, y2, tx, ty, sx, sy, rot)
    ax.plot([x1, x2], [y1, y2], 'k-', linewidth=0.4)


def draw_lwpolyline(ax, data, tx, ty, sx, sy, rot):
    xs = get_all_vals(data, 10)
    ys = get_all_vals(data, 20)
    flag = get_val(data, 70, 0)
    closed = (int(flag) & 1) == 1 if flag is not None else False

    if len(xs) != len(ys) or len(xs) == 0:
        return

    txs, tys = [], []
    for x, y in zip(xs, ys):
        px, py = transform_point(x, y, tx, ty, sx, sy, rot)
        txs.append(px)
        tys.append(py)

    if closed:
        txs.append(txs[0])
        tys.append(tys[0])

    ax.plot(txs, tys, 'k-', linewidth=0.4)


def draw_circle(ax, data, tx, ty, sx, sy, rot):
    cx = get_val(data, 10, 0)
    cy = get_val(data, 20, 0)
    r = get_val(data, 40, 1)
    cx, cy = transform_point(cx, cy, tx, ty, sx, sy, rot)
    r_scaled = r * abs(sx)
    circle = plt.Circle((cx, cy), r_scaled, fill=False, edgecolor='black', linewidth=0.4)
    ax.add_patch(circle)


def draw_arc(ax, data, tx, ty, sx, sy, rot):
    cx = get_val(data, 10, 0)
    cy = get_val(data, 20, 0)
    r = get_val(data, 40, 1)
    start = get_val(data, 50, 0)
    end = get_val(data, 51, 360)
    cx, cy = transform_point(cx, cy, tx, ty, sx, sy, rot)
    r_scaled = r * abs(sx)
    arc = MplArc((cx, cy), 2 * r_scaled, 2 * r_scaled, angle=rot,
                 theta1=start, theta2=end,
                 edgecolor='black', linewidth=0.4, fill=False)
    ax.add_patch(arc)


def draw_spline(ax, data, tx, ty, sx, sy, rot):
    xs = get_all_vals(data, 10)
    ys = get_all_vals(data, 20)
    if len(xs) == len(ys) and len(xs) > 1:
        txs, tys = [], []
        for x, y in zip(xs, ys):
            px, py = transform_point(x, y, tx, ty, sx, sy, rot)
            txs.append(px)
            tys.append(py)
        ax.plot(txs, tys, 'k-', linewidth=0.4)


def draw_entity(ax, entity, tx=0, ty=0, sx=1, sy=1, rot=0):
    etype = entity['type']
    d = entity['data']

    if etype in TEXT_TYPES:
        return False

    try:
        if etype == 'LINE':
            draw_line(ax, d, tx, ty, sx, sy, rot)
        elif etype in ('LWPOLYLINE', 'POLYLINE'):
            draw_lwpolyline(ax, d, tx, ty, sx, sy, rot)
        elif etype == 'CIRCLE':
            draw_circle(ax, d, tx, ty, sx, sy, rot)
        elif etype == 'ARC':
            draw_arc(ax, d, tx, ty, sx, sy, rot)
        elif etype == 'SPLINE':
            draw_spline(ax, d, tx, ty, sx, sy, rot)
        elif etype in ('POINT', 'SOLID', 'DIMENSION'):
            return False
        else:
            return False
        return True
    except Exception as ex:
        return False


def resolve_and_draw(ax, entities, blocks, tx=0, ty=0, sx=1, sy=1, rot=0, depth=0):
    if depth > 10:
        return 0

    drawn = 0
    for entity in entities:
        etype = entity['type']
        d = entity['data']

        if etype in TEXT_TYPES:
            continue

        if etype == 'INSERT':
            block_name = get_val(d, 2, '', as_float=False)
            ins_x = get_val(d, 10, 0)
            ins_y = get_val(d, 20, 0)
            ins_sx = get_val(d, 41, 1)
            ins_sy = get_val(d, 42, 1)
            ins_rot = get_val(d, 50, 0)

            new_sx = sx * ins_sx
            new_sy = sy * ins_sy
            rad = math.radians(rot)
            rx = ins_x * sx * math.cos(rad) - ins_y * sy * math.sin(rad)
            ry = ins_x * sx * math.sin(rad) + ins_y * sy * math.cos(rad)
            new_tx = tx + rx
            new_ty = ty + ry
            new_rot = rot + ins_rot

            if block_name in blocks:
                drawn += resolve_and_draw(ax, blocks[block_name], blocks,
                                          new_tx, new_ty, new_sx, new_sy, new_rot,
                                          depth + 1)
            continue

        if draw_entity(ax, entity, tx, ty, sx, sy, rot):
            drawn += 1

    return drawn


# ─── ANA İŞLEM ───

def main():
    input_file = 'yerlesim.dxf'
    output_file = 'yerlesim_no_text.png'

    print("DXF dosyası okunuyor...")
    pairs = read_dxf_pairs(input_file)

    print("Bloklar parse ediliyor...")
    blocks = parse_blocks(pairs)
    print(f"  {len(blocks)} blok bulundu")

    print("ENTITIES section parse ediliyor...")
    entities = extract_section_entities(pairs, 'ENTITIES')
    print(f"  {len(entities)} entity bulundu")

    # ─── BOUNDING BOX HESAPLA ───
    print("\nBounding box hesaplanıyor...")
    all_x, all_y = collect_all_points(entities, blocks)
    print(f"  Toplam nokta: {len(all_x)}")

    x_min, x_max = min(all_x), max(all_x)
    y_min, y_max = min(all_y), max(all_y)
    print(f"  Ham extent: X=[{x_min:.1f}, {x_max:.1f}] Y=[{y_min:.1f}, {y_max:.1f}]")

    # IQR ile aşırı uzak noktaları (outlier) tespit et ve hariç tut
    import numpy as np
    ax_arr = np.array(all_x)
    ay_arr = np.array(all_y)

    # Y ekseni için outlier tespiti (o uzak LINE için)
    q1_y, q3_y = np.percentile(ay_arr, [1, 99])
    iqr_y = q3_y - q1_y
    y_lower = q1_y - 3 * iqr_y
    y_upper = q3_y + 3 * iqr_y

    q1_x, q3_x = np.percentile(ax_arr, [1, 99])
    iqr_x = q3_x - q1_x
    x_lower = q1_x - 3 * iqr_x
    x_upper = q3_x + 3 * iqr_x

    mask = (ax_arr >= x_lower) & (ax_arr <= x_upper) & (ay_arr >= y_lower) & (ay_arr <= y_upper)
    filtered_x = ax_arr[mask]
    filtered_y = ay_arr[mask]

    x_min, x_max = filtered_x.min(), filtered_x.max()
    y_min, y_max = filtered_y.min(), filtered_y.max()

    width = x_max - x_min
    height = y_max - y_min
    print(f"  Filtrelenmiş extent: X=[{x_min:.1f}, {x_max:.1f}] Y=[{y_min:.1f}, {y_max:.1f}]")
    print(f"  Boyut: {width:.1f} x {height:.1f}")
    print(f"  En-boy oranı: {width/height:.2f}")

    # ─── SCALE & FİGSİZE HESAPLA ───
    # Kamera kalibrasyonu: 4.3448 px/mm
    # Canvas bu scale'de çizilir, ardından üst/alttan simetrik kırpılarak
    # boy = TARGET_H_PX yapılır. Böylece scale bozulmaz.
    SCALE_PX_PER_MM = 4.3448
    TARGET_H_PX = 3840
    DPI = 100

    canvas_w_px = int(round(width * SCALE_PX_PER_MM))
    canvas_h_px = int(round(height * SCALE_PX_PER_MM))
    fig_w = canvas_w_px / DPI
    fig_h = canvas_h_px / DPI

    print(f"  Kamera scale: {SCALE_PX_PER_MM} px/mm")
    print(f"  Canvas tam boyut: {canvas_w_px} x {canvas_h_px} px")
    print(f"  Kırpma sonrası: {canvas_w_px} x {TARGET_H_PX} px")

    # ─── ÇİZİM ───
    print("\nÇizim yapılıyor (TEXT'ler atlanacak)...")
    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h), dpi=DPI)
    ax.set_aspect('equal')

    drawn = resolve_and_draw(ax, entities, blocks)
    print(f"  Çizilen geometri sayısı: {drawn}")

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    ax.axis('off')
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(output_file, dpi=DPI, pad_inches=0,
                facecolor='white', edgecolor='none')
    plt.close()

    # ─── DİKEY KIRPMA: üst/alttan simetrik, boy = TARGET_H_PX ───
    import cv2
    img = cv2.imread(output_file)
    if img is not None:
        h_px, w_px = img.shape[:2]
        print(f"  Kaydedilen boyut: {w_px} x {h_px} px")
        if h_px > TARGET_H_PX:
            margin = (h_px - TARGET_H_PX) // 2
            img = img[margin: margin + TARGET_H_PX, :]
        elif h_px < TARGET_H_PX:
            pad_top = (TARGET_H_PX - h_px) // 2
            pad_bot = TARGET_H_PX - h_px - pad_top
            img = cv2.copyMakeBorder(img, pad_top, pad_bot, 0, 0,
                                     cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.imwrite(output_file, img)
        print(f"\nPNG kaydedildi: {output_file}  ({img.shape[1]} x {img.shape[0]} px)")
    else:
        print(f"\nPNG kaydedildi: {output_file}")


if __name__ == '__main__':
    main()