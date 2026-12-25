//! CIF 1.1 reader.
//!
//! The file is kept as one byte buffer. A value is a packed 8-byte reference into it, so
//! reading allocates nothing per value and typed columns are decoded only when asked for.
//! Nothing is guessed: whether a value was quoted is kept, and it becomes a number only
//! when the caller asks for numbers.

use std::fmt;
use std::ops::Range;

use rustc_hash::FxHashMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CifError {
    pub line: usize,
    pub message: String,
}

impl fmt::Display for CifError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for CifError {}

/// One value: a 32-bit offset, a 31-bit length and a flag set for quoted and text values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Value(u64);

const QUOTED: u64 = 1 << 63;
const MAX_LEN: usize = (1 << 31) - 1;

impl Value {
    fn new(range: Range<usize>, quoted: bool) -> Self {
        let flag = if quoted { QUOTED } else { 0 };
        Value(flag | ((range.len() as u64) << 32) | range.start as u64)
    }

    pub fn bytes(self, data: &[u8]) -> &[u8] {
        let start = (self.0 & 0xffff_ffff) as usize;
        let len = ((self.0 & !QUOTED) >> 32) as usize;
        &data[start..start + len]
    }

    /// The bytes, or None for an unquoted `?` (unknown) or `.` (not applicable).
    pub fn present(self, data: &[u8]) -> Option<&[u8]> {
        let bytes = self.bytes(data);
        let missing = self.0 & QUOTED == 0 && (bytes == b"?" || bytes == b".");
        (!missing).then_some(bytes)
    }
}

/// The items of one category: a loop, or key-value pairs as a table of one row.
#[derive(Debug, Default)]
pub struct Table {
    pub name: String,
    pub columns: Vec<String>,
    values: Vec<Value>, // row-major
}

impl Table {
    pub fn n_rows(&self) -> usize {
        self.values.len().checked_div(self.columns.len()).unwrap_or(0)
    }

    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.columns.iter().position(|c| c.eq_ignore_ascii_case(name))
    }

    pub fn column(&self, index: usize) -> impl Iterator<Item = Value> + '_ {
        self.values.iter().skip(index).step_by(self.columns.len().max(1)).copied()
    }

    /// Add the columns of `other`, which must have as many rows and no column in common.
    fn merge(&mut self, other: Table) -> Result<(), String> {
        if let Some(c) = other.columns.iter().find(|c| self.column_index(c).is_some()) {
            return Err(format!("_{}.{} is given twice", self.name, c));
        }
        if self.n_rows() != other.n_rows() {
            return Err(format!("category _{} is split into unequal parts", self.name));
        }
        let (a, b) = (self.columns.len(), other.columns.len());
        let rows = self.values.chunks(a).zip(other.values.chunks(b));
        self.values = rows.flat_map(|(x, y)| x.iter().chain(y)).copied().collect();
        self.columns.extend(other.columns);
        Ok(())
    }
}

/// A data block, or a save frame of a dictionary.
#[derive(Debug, Default)]
pub struct Block {
    pub name: String,
    pub tables: Vec<Table>,
    index: FxHashMap<String, usize>,
}

impl Block {
    pub fn find(&self, category: &str) -> Option<usize> {
        self.index.get(&category.to_ascii_lowercase()).copied()
    }

    fn insert(&mut self, table: Table) -> Result<(), String> {
        let key = table.name.to_ascii_lowercase();
        if let Some(&at) = self.index.get(&key) {
            return self.tables[at].merge(table);
        }
        self.index.insert(key, self.tables.len());
        self.tables.push(table);
        Ok(())
    }

    /// Add one key-value pair; consecutive pairs of a category extend its single row.
    fn insert_pair(&mut self, category: &str, column: &str, value: Value) -> Result<(), String> {
        if let Some(last) = self.tables.last_mut() {
            if last.name == category && last.n_rows() == 1 && last.column_index(column).is_none() {
                last.columns.push(column.to_owned());
                last.values.push(value);
                return Ok(());
            }
        }
        self.insert(Table {
            name: category.to_owned(),
            columns: vec![column.to_owned()],
            values: vec![value],
        })
    }
}

#[derive(Debug)]
enum Token {
    Block(Range<usize>),
    Frame(Range<usize>), // empty name: end of the frame
    Loop,
    Tag(Range<usize>),
    Value(Value),
    End,
}

struct Lexer<'a> {
    data: &'a [u8],
    at: usize,
}

fn starts_with_keyword(token: &[u8], keyword: &[u8]) -> bool {
    token.len() >= keyword.len() && token[..keyword.len()].eq_ignore_ascii_case(keyword)
}

impl Lexer<'_> {
    fn error(&self, at: usize, message: impl Into<String>) -> CifError {
        let line = 1 + self.data[..at.min(self.data.len())].iter().filter(|&&b| b == b'\n').count();
        CifError { line, message: message.into() }
    }

    fn line_end(&self, from: usize) -> usize {
        let rest = &self.data[from..];
        rest.iter().position(|&b| b == b'\n').map_or(self.data.len(), |n| from + n)
    }

    fn skip_blank(&mut self) {
        while let Some(&b) = self.data.get(self.at) {
            if b == b'#' {
                self.at = self.line_end(self.at);
            } else if b.is_ascii_whitespace() || b == 0 {
                self.at += 1;
            } else {
                break;
            }
        }
    }

    /// A text field: from a `;` that starts a line to the next `;` that starts a line.
    fn text(&mut self) -> Result<Value, CifError> {
        let start = self.at + 1;
        let mut end = self.line_end(start);
        while end < self.data.len() {
            if self.data.get(end + 1) == Some(&b';') {
                self.at = end + 2;
                let stop = if end > start && self.data[end - 1] == b'\r' { end - 1 } else { end };
                return self.value(start..stop, true);
            }
            end = self.line_end(end + 1);
        }
        Err(self.error(start, "text field is never closed"))
    }

    /// A quoted string ends at a quote followed by whitespace, so `'5'-end'` is one value.
    fn quoted(&mut self, quote: u8) -> Result<Value, CifError> {
        let start = self.at + 1;
        let end = self.line_end(start);
        let mut at = start;
        while at < end {
            let closes = self.data.get(at + 1).is_none_or(u8::is_ascii_whitespace);
            if self.data[at] == quote && closes {
                self.at = at + 1;
                return self.value(start..at, true);
            }
            at += 1;
        }
        Err(self.error(start, "quoted string is not closed on its line"))
    }

    fn value(&self, range: Range<usize>, quoted: bool) -> Result<Value, CifError> {
        if range.len() > MAX_LEN {
            return Err(self.error(range.start, "value is longer than 2 GiB"));
        }
        Ok(Value::new(range, quoted))
    }

    fn next(&mut self) -> Result<Token, CifError> {
        self.skip_blank();
        let start = self.at;
        let Some(&first) = self.data.get(start) else {
            return Ok(Token::End);
        };
        if first == b';' && (start == 0 || self.data[start - 1] == b'\n') {
            return self.text().map(Token::Value);
        }
        if first == b'\'' || first == b'"' {
            return self.quoted(first).map(Token::Value);
        }
        let rest = &self.data[start..];
        let len = rest.iter().position(u8::is_ascii_whitespace).unwrap_or(rest.len());
        self.at = start + len;
        let token = &rest[..len];
        match first {
            b'_' => return Ok(Token::Tag(start..self.at)),
            b'd' | b'D' if starts_with_keyword(token, b"data_") => {
                return Ok(Token::Block(start + 5..self.at));
            }
            b's' | b'S' if starts_with_keyword(token, b"save_") => {
                return Ok(Token::Frame(start + 5..self.at));
            }
            b'l' | b'L' if token.eq_ignore_ascii_case(b"loop_") => return Ok(Token::Loop),
            b'g' | b'G' | b's' | b'S'
                if token.eq_ignore_ascii_case(b"global_")
                    || token.eq_ignore_ascii_case(b"stop_") =>
            {
                return Err(self.error(start, "global_ and stop_ are not allowed in CIF"));
            }
            _ => {}
        }
        self.value(start..self.at, false).map(Token::Value)
    }
}

/// `_atom_site.id` as (`atom_site`, `id`). A tag without a dot is its own category.
fn split_tag(tag: &str) -> (&str, &str) {
    let tag = &tag[1..];
    tag.split_once('.').unwrap_or((tag, "value"))
}

fn text(data: &[u8], range: Range<usize>) -> String {
    String::from_utf8_lossy(&data[range]).into_owned()
}

pub fn parse(data: &[u8]) -> Result<Vec<Block>, CifError> {
    let mut lexer = Lexer { data, at: 0 };
    if data.len() > u32::MAX as usize {
        return Err(lexer.error(0, "files over 4 GiB are not supported"));
    }
    if data.starts_with(b"\xef\xbb\xbf") {
        lexer.at = 3; // UTF-8 byte order mark
    }
    let mut blocks: Vec<Block> = Vec::new();
    let mut parent = None; // the data block; `current` differs from it in a save frame
    let mut current: Option<usize> = None;
    let mut token = lexer.next()?;
    loop {
        let here = lexer.at;
        token = match token {
            Token::End => break,
            Token::Block(name) => {
                blocks.push(Block { name: text(data, name), ..Block::default() });
                parent = Some(blocks.len() - 1);
                current = parent;
                lexer.next()?
            }
            Token::Frame(name) if name.is_empty() => {
                if current == parent {
                    return Err(lexer.error(here, "save_ closes a frame that is not open"));
                }
                current = parent;
                lexer.next()?
            }
            Token::Frame(name) => {
                if parent.is_none() || current != parent {
                    return Err(lexer.error(here, "save frame outside a data block"));
                }
                blocks.push(Block { name: text(data, name), ..Block::default() });
                current = Some(blocks.len() - 1);
                lexer.next()?
            }
            Token::Value(value) => {
                let shown =
                    String::from_utf8_lossy(value.bytes(data)).chars().take(40).collect::<String>();
                return Err(lexer.error(here, format!("value {shown:?} has no tag")));
            }
            Token::Tag(tag) => {
                let at =
                    current.ok_or_else(|| lexer.error(here, "tag before the first data_ block"))?;
                let name = text(data, tag);
                let (category, column) = split_tag(&name);
                let Token::Value(value) = lexer.next()? else {
                    return Err(lexer.error(here, format!("{name} has no value")));
                };
                blocks[at]
                    .insert_pair(category, column, value)
                    .map_err(|m| lexer.error(here, m))?;
                lexer.next()?
            }
            Token::Loop => {
                let at = current
                    .ok_or_else(|| lexer.error(here, "loop_ before the first data_ block"))?;
                let (tables, following) = parse_loop(&mut lexer)?;
                for table in tables {
                    blocks[at].insert(table).map_err(|m| lexer.error(here, m))?;
                }
                following
            }
        };
    }
    Ok(blocks)
}

/// Read a loop after its `loop_`; also return the token that ended it.
fn parse_loop(lexer: &mut Lexer) -> Result<(Vec<Table>, Token), CifError> {
    let start = lexer.at;
    let mut tags = Vec::new();
    let mut token = lexer.next()?;
    while let Token::Tag(tag) = token {
        tags.push(text(lexer.data, tag));
        token = lexer.next()?;
    }
    if tags.is_empty() {
        return Err(lexer.error(start, "loop_ without tags"));
    }
    let mut values = Vec::new();
    while let Token::Value(value) = token {
        values.push(value);
        token = lexer.next()?;
    }
    let width = tags.len();
    if values.len() % width != 0 {
        let message =
            format!("loop of {} has {} values for {width} columns", tags[0], values.len());
        return Err(lexer.error(start, message));
    }
    // A loop normally holds one category; one that mixes them is split.
    let mut parts: Vec<(Table, Vec<usize>)> = Vec::new();
    for (i, tag) in tags.iter().enumerate() {
        let (category, column) = split_tag(tag);
        let known = parts.iter().position(|(t, _)| t.name.eq_ignore_ascii_case(category));
        let at = known.unwrap_or_else(|| {
            parts.push((Table { name: category.to_owned(), ..Table::default() }, Vec::new()));
            parts.len() - 1
        });
        let (table, picks) = &mut parts[at];
        if table.column_index(column).is_some() {
            return Err(lexer.error(start, format!("{tag} appears twice in a loop")));
        }
        table.columns.push(column.to_owned());
        picks.push(i);
    }
    if parts.len() == 1 {
        parts[0].0.values = values;
    } else {
        for (table, picks) in &mut parts {
            table.values =
                values.chunks(width).flat_map(|row| picks.iter().map(|&i| row[i])).collect();
        }
    }
    Ok((parts.into_iter().map(|(table, _)| table).collect(), token))
}

/// Dictionary-encode a column: a code per row and the distinct values in order of first
/// appearance. Missing values are encoded as `missing`.
pub fn encode<'a>(
    data: &'a [u8],
    column: impl Iterator<Item = Value>,
    missing: &'a [u8],
) -> (Vec<i32>, Vec<&'a [u8]>) {
    let mut codes = Vec::with_capacity(column.size_hint().0);
    let mut categories: Vec<&[u8]> = Vec::new();
    let mut lookup: FxHashMap<&[u8], i32> = FxHashMap::default();
    let mut previous: Option<(&[u8], i32)> = None;
    for value in column {
        let bytes = value.present(data).unwrap_or(missing);
        let code = match previous {
            Some((last, code)) if last == bytes => code,
            _ => *lookup.entry(bytes).or_insert_with(|| {
                categories.push(bytes);
                (categories.len() - 1) as i32
            }),
        };
        previous = Some((bytes, code));
        codes.push(code);
    }
    (codes, categories)
}

/// A CIF number without its standard uncertainty: `1.234(5)` is 1.234.
fn number(bytes: &[u8]) -> Option<&str> {
    let end = bytes.iter().position(|&b| b == b'(').unwrap_or(bytes.len());
    std::str::from_utf8(&bytes[..end]).ok()
}

pub fn parse_float(bytes: &[u8]) -> Option<f64> {
    number(bytes)?.parse().ok()
}

pub fn parse_int(bytes: &[u8]) -> Option<i64> {
    number(bytes)?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell(
        data: &[u8],
        blocks: &[Block],
        category: &str,
        column: &str,
        row: usize,
    ) -> Option<String> {
        let table = &blocks[0].tables[blocks[0].find(category).unwrap()];
        let value = table.column(table.column_index(column).unwrap()).nth(row).unwrap();
        value.present(data).map(|b| String::from_utf8(b.to_vec()).unwrap())
    }

    #[test]
    fn quotes_text_and_missing_values() {
        let data = b"data_X\n_a.p 'O5'' # c\n_a.q \"it's\"\n_a.r '.'\n_a.s .\n_a.t ?\n_a.u\n;one\n; two\n;\n_a.v a#b\n";
        // `; two` starts with a semicolon in column one, so the text ends before it
        assert!(parse(data).is_err());
        let data = b"data_X\n_a.p 'O5'' # c\n_a.q \"it's\"\n_a.r '.'\n_a.s .\n_a.u\n;one\n two;\n;\n_a.v a#b\n";
        let blocks = parse(data).unwrap();
        let get = |c| cell(data, &blocks, "a", c, 0);
        assert_eq!(get("p").as_deref(), Some("O5'"));
        assert_eq!(get("q").as_deref(), Some("it's"));
        assert_eq!(get("r").as_deref(), Some("."));
        assert_eq!(get("s"), None);
        assert_eq!(get("u").as_deref(), Some("one\n two;"));
        assert_eq!(get("v").as_deref(), Some("a#b"));
    }

    #[test]
    fn loops_and_errors_with_lines() {
        let data = b"data_X\nloop_\n_a.x\n_a.y\n1 2\n3 4\n_b.z 5\n";
        let blocks = parse(data).unwrap();
        assert_eq!(cell(data, &blocks, "A", "Y", 1).as_deref(), Some("4"));
        assert_eq!(cell(data, &blocks, "b", "z", 0).as_deref(), Some("5"));
        assert_eq!(parse(b"data_X\nloop_\n_a.x\n_a.y\n1 2 3\n").unwrap_err().line, 2);
        assert_eq!(parse(b"data_X\n_a.x 'open\n").unwrap_err().line, 2);
    }

    #[test]
    fn numbers() {
        assert_eq!(parse_float(b"-1.5(12)"), Some(-1.5));
        assert_eq!(parse_int(b"004"), Some(4));
        assert_eq!(parse_int(b"1A"), None);
    }
}
