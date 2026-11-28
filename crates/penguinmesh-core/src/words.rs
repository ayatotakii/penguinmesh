//! How counts are written in messages, on the command line and in the
//! window alike: the noun in the singular when there is one.

/// The noun for `n` of a thing named `singular`: the singular for one,
/// else the plural.
pub fn noun(n: usize, singular: &str) -> String {
    if n == 1 {
        return singular.to_string();
    }
    match singular {
        "hexahedron" => "hexahedra".into(),
        "tetrahedron" => "tetrahedra".into(),
        "vertex" => "vertices".into(),
        "this" => "these".into(),
        "it" => "they".into(),
        "is" => "are".into(),
        "has" => "have".into(),
        "was" => "were".into(),
        _ if singular.ends_with("ch") || singular.ends_with('s') || singular.ends_with('x') => {
            format!("{singular}es")
        }
        _ => format!("{singular}s"),
    }
}

/// A count with its noun: "1 ridge", "3 ridges", "2 patches".
pub fn count(n: usize, singular: &str) -> String {
    format!("{n} {}", noun(n, singular))
}

/// Things named by their numbers: "ridge 5", "ridges 3 and 4", "ridges 3,
/// 4 and 7"; with more than `most` of them, how many there are ("6
/// ridges").
pub fn numbered(singular: &str, numbers: &[impl std::fmt::Display], most: usize) -> String {
    match numbers {
        [] => format!("no {}", noun(0, singular)),
        [one] => format!("{singular} {one}"),
        many if many.len() > most => count(many.len(), singular),
        many => {
            let (last, rest) = many.split_last().expect("more than one");
            let rest: Vec<String> = rest.iter().map(ToString::to_string).collect();
            format!(
                "{} {} and {last}",
                noun(many.len(), singular),
                rest.join(", ")
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_thing_is_named_in_the_singular() {
        assert_eq!(count(1, "part"), "1 part");
        assert_eq!(count(0, "part"), "0 parts");
        assert_eq!(count(2, "ridge"), "2 ridges");
        assert_eq!(count(1, "patch"), "1 patch");
        assert_eq!(count(3, "patch"), "3 patches");
        assert_eq!(count(1, "hexahedron"), "1 hexahedron");
        assert_eq!(count(5, "hexahedron"), "5 hexahedra");
        assert_eq!(count(2, "tetrahedron"), "2 tetrahedra");
        assert_eq!(count(4, "box"), "4 boxes");
        assert_eq!(numbered("ridge", &[5], 4), "ridge 5");
        assert_eq!(numbered("ridge", &[3, 4], 4), "ridges 3 and 4");
        assert_eq!(numbered("patch", &[1, 2, 7], 4), "patches 1, 2 and 7");
        assert_eq!(numbered("ridge", &[1, 2, 3, 4, 5], 4), "5 ridges");
    }
}
