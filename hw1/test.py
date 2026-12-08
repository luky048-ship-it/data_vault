import polars as pl

# нужен polars >= 1.0 (если старее: uv add --upgrade polars)
pl.Config.set_tbl_rows(60)
pl.Config.set_tbl_cols(20)
pl.Config.set_fmt_str_lengths(50)

# ВАЖНО: Postal Code читаем строкой, чтобы не терять ведущие нули при хэшировании
df = pl.read_csv("scripts/SampleSuperstore.csv", schema_overrides={"Postal Code": pl.Utf8})
sep = "=" * 90

# ------------------------------------------------------------------ 1. Обзор
print(sep); print("1. ОБЩИЙ ОБЗОР"); print(sep)
print(f"Строк: {df.height}, столбцов: {df.width}")
for name, dtype in df.schema.items():
    print(f"  {name:<15} {dtype}")

# ------------------------------------------------------------- 2. Ключи
print("\n" + sep); print("2. ЕСТЬ ЛИ КЛЮЧИ?"); print(sep)
id_cols = [c for c in df.columns if any(t in c.lower() for t in ("id", "key", "no"))]
print(f"Столбцы, похожие на идентификаторы: {id_cols or 'НЕТ'}")
expected = ["Row ID", "Order ID", "Order Date", "Ship Date", "Customer ID",
            "Customer Name", "Product ID", "Product Name"]
print(f"Есть в полной версии, но отсутствуют здесь: {[c for c in expected if c not in df.columns]}")

# ------------------------------------------------------------- 3. Пропуски
print("\n" + sep); print("3. ПРОПУСКИ"); print(sep)
nulls = (df.null_count()
         .transpose(include_header=True, header_name="column", column_names=["nulls"])
         .filter(pl.col("nulls") > 0))
print(nulls if nulls.height else "Пропусков нет")

# ------------------------------------------------------------- 4. Дубликаты
print("\n" + sep); print("4. ДУБЛИКАТЫ"); print(sep)
print(f"Полных дубликатов строк: {df.height - df.unique().height}")

# ------------------------------------------------------------- 5. Кардинальность
print("\n" + sep); print("5. КАРДИНАЛЬНОСТЬ (основа для решения хаб/атрибут)"); print(sep)
print(df.select(pl.all().n_unique())
      .transpose(include_header=True, header_name="column", column_names=["n_unique"])
      .with_columns((pl.col("n_unique") / df.height * 100).round(1).alias("pct"))
      .sort("n_unique", descending=True))

# ------------------------------------------------------------- 6. Категориальные значения
print("\n" + sep); print("6. ЗНАЧЕНИЯ НИЗКОКАРДИНАЛЬНЫХ ПОЛЕЙ (<= 20)"); print(sep)
for col in df.columns:
    if df[col].n_unique() <= 20:
        print(f"\n--- {col} ---")
        print(df.group_by(col).len().sort("len", descending=True))

# ------------------------------------------------------------- 7. Функциональные зависимости
print("\n" + sep); print("7. ФУНКЦИОНАЛЬНЫЕ ЗАВИСИМОСТИ (что определяет что)"); print(sep)

def fd(det: str, dep: str):
    bad = (df.group_by(det)
           .agg(pl.col(dep).n_unique().alias("n"))
           .filter(pl.col("n") > 1)
           .sort("n", descending=True))
    status = "ДА (строгая 1->1)" if bad.height == 0 else f"НЕТ ({bad.height} нарушений)"
    print(f"  {det:<13} -> {dep:<13}: {status}")
    return bad

v_pc_city = fd("Postal Code", "City")
v_city_st = fd("City", "State")
fd("Sub-Category", "Category")
fd("State", "Region")

print("\nПримеры нарушений 'Postal Code -> City':"); print(v_pc_city.head(5))
print("\nПримеры нарушений 'City -> State':"); print(v_city_st.head(5))

# ------------------------------------------------------------- 8. Кандидаты в бизнес-ключи хабов
print("\n" + sep); print("8. УНИКАЛЬНОСТЬ КОМБИНАЦИЙ (кандидаты в BK хабов)"); print(sep)
for name, cols in {
    "География: Country+State+City+PostalCode": ["Country", "State", "City", "Postal Code"],
    "Продукт: Category+Sub-Category":           ["Category", "Sub-Category"],
    "Сегмент: Segment":                         ["Segment"],
    "Доставка: Ship Mode":                      ["Ship Mode"],
}.items():
    print(f"  {name}: {df.select(cols).n_unique()} комбинаций")

# ------------------------------------------------------------- 9. Зерно данных
print("\n" + sep); print("9. ЗЕРНО (одинаковые комбинации измерений)"); print(sep)
dims = ["Ship Mode", "Segment", "Country", "City", "State", "Postal Code",
        "Region", "Category", "Sub-Category"]
same = df.select(dims).is_duplicated().sum()
print(f"Строк с одинаковым набором ВСЕХ измерений: {same} из {df.height}")
print(">>> Если > 0 — link не может быть уникален по строкам, меры идут в спутник link'а")

# ------------------------------------------------------------- 10. Меры
print("\n" + sep); print("10. ЧИСЛОВЫЕ МЕРЫ"); print(sep)
print(df.select(["Sales", "Quantity", "Discount", "Profit"]).describe())
neg = df.filter(pl.col("Profit") < 0)
print(f"\nУбыточных строк: {neg.height} ({neg.height / df.height * 100:.1f}%), "
      f"суммарный убыток: {neg['Profit'].sum():,.2f}")
print(f"Строк с Sales = 0: {df.filter(pl.col('Sales') == 0).height}")
print(f"Уникальные Discount: {sorted(df['Discount'].unique().to_list())}")

# ------------------------------------------------------------- 11. Postal Code: ведущие нули
print("=" * 90); print("11. POSTAL CODE: потерянные ведущие нули"); print("=" * 90)
print(df.select(pl.col("Postal Code").str.len_chars().alias("pc_len"))
      .group_by("pc_len").agg(pl.len().alias("rows")).sort("pc_len"))

short = df.filter(pl.col("Postal Code").str.len_chars() < 5)
print(f"\nСтрок с индексами короче 5 символов: {short.height}")
if short.height:
    print(short.select("Postal Code", "State").unique().sort("Postal Code").head(10))
    print(">>> Лечение при загрузке: lpad(postal_code, 5, '0')")

print("\n" + "=" * 90); print("12. ПРОБЕЛЫ/РЕГИСТР (критично для хэш-ключей)"); print("=" * 90)
for col, t in df.schema.items():
    if t == pl.Utf8:
        ws = df.filter(pl.col(col) != pl.col(col).str.strip_chars()).height
        u_raw = df.select(pl.col(col).str.strip_chars()).n_unique()
        u_low = df.select(pl.col(col).str.strip_chars().str.to_lowercase()).n_unique()
        print(f"  {col:<13} лишние пробелы: {ws:>4}, коллизий регистра: {u_raw - u_low}")

