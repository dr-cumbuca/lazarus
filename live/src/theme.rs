//! Flat dark theme with a single teal accent.

use eframe::egui::{self, Color32, CornerRadius, FontFamily, FontId, Stroke, TextStyle, vec2};

pub const BG: Color32 = Color32::from_rgb(0x14, 0x16, 0x18);
pub const SURFACE: Color32 = Color32::from_rgb(0x1B, 0x1E, 0x21);
pub const RAISED: Color32 = Color32::from_rgb(0x23, 0x27, 0x2B);
pub const HOVER: Color32 = Color32::from_rgb(0x2B, 0x30, 0x35);
pub const BORDER: Color32 = Color32::from_rgb(0x2E, 0x33, 0x38);
pub const FG: Color32 = Color32::from_rgb(0xE9, 0xEC, 0xEF);
pub const MUTED: Color32 = Color32::from_rgb(0xA9, 0xB0, 0xB8);
pub const ACCENT: Color32 = Color32::from_rgb(0x0F, 0x76, 0x6E);
pub const ACCENT_LIGHT: Color32 = Color32::from_rgb(0x5E, 0xC4, 0xB6);
pub const WARN: Color32 = Color32::from_rgb(0xF2, 0xC1, 0x4E);
pub const ERROR: Color32 = Color32::from_rgb(0xFF, 0x8A, 0x80);
pub const GRID_BLUE: Color32 = Color32::from_rgb(90, 200, 250);

pub fn heading_family() -> FontFamily {
    FontFamily::Name("heading".into())
}

fn load(candidates: &[&str]) -> Option<Vec<u8>> {
    candidates.iter().find_map(|p| std::fs::read(p).ok())
}

pub fn apply(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let add = |fonts: &mut egui::FontDefinitions, name: &str, data: Vec<u8>| {
        fonts.font_data.insert(
            name.into(),
            std::sync::Arc::new(egui::FontData::from_owned(data)),
        );
    };
    let body = load(&[
        "/usr/share/fonts/opentype/fira/FiraSans-Regular.otf",
        "/usr/share/fonts/truetype/firacode/FiraSans-Regular.ttf",
        "/usr/share/fonts/opentype/cantarell/Cantarell-Regular.otf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    ]);
    if let Some(b) = body {
        add(&mut fonts, "body", b);
        fonts
            .families
            .entry(FontFamily::Proportional)
            .or_default()
            .insert(0, "body".into());
    }
    let mut heading = fonts.families[&FontFamily::Proportional].clone();
    if let Some(b) = load(&[
        "/usr/share/fonts/opentype/fira/FiraSans-SemiBold.otf",
        "/usr/share/fonts/opentype/cantarell/Cantarell-Bold.otf",
        "/usr/share/fonts/truetype/noto/NotoSans-SemiBold.ttf",
    ]) {
        add(&mut fonts, "heading", b);
        heading.insert(0, "heading".into());
    }
    fonts.families.insert(heading_family(), heading);
    if let Some(b) = load(&["/usr/share/fonts/opentype/fira/FiraMono-Regular.otf"]) {
        add(&mut fonts, "mono", b);
        fonts
            .families
            .entry(FontFamily::Monospace)
            .or_default()
            .insert(0, "mono".into());
    }
    ctx.set_fonts(fonts);
    ctx.set_theme(egui::Theme::Dark);
    ctx.all_styles_mut(|s| {
        s.text_styles = [
            (TextStyle::Small, FontId::proportional(12.0)),
            (TextStyle::Body, FontId::proportional(14.0)),
            (TextStyle::Button, FontId::proportional(14.0)),
            (TextStyle::Heading, FontId::new(18.0, heading_family())),
            (TextStyle::Monospace, FontId::monospace(12.5)),
        ]
        .into();
        s.animation_time = 0.0;
        s.scroll_animation = egui::style::ScrollAnimation::none();
        s.spacing.item_spacing = vec2(8.0, 7.0);
        s.spacing.button_padding = vec2(12.0, 6.0);
        s.spacing.interact_size = vec2(40.0, 28.0);
        s.spacing.combo_width = 170.0;
        s.spacing.icon_width = 16.0;
        let v = &mut s.visuals;
        *v = egui::Visuals::dark();
        v.panel_fill = BG;
        v.window_fill = SURFACE;
        v.extreme_bg_color = Color32::from_rgb(0x10, 0x12, 0x14);
        v.faint_bg_color = SURFACE;
        v.text_edit_bg_color = Some(Color32::from_rgb(0x10, 0x12, 0x14));
        v.window_stroke = Stroke::new(1.0, BORDER);
        v.window_shadow = egui::Shadow::NONE;
        v.popup_shadow = egui::Shadow::NONE;
        v.window_corner_radius = CornerRadius::same(6);
        v.menu_corner_radius = CornerRadius::same(6);
        v.selection.bg_fill = ACCENT;
        v.selection.stroke = Stroke::new(1.0, Color32::WHITE);
        v.hyperlink_color = ACCENT_LIGHT;
        v.warn_fg_color = WARN;
        v.error_fg_color = ERROR;
        v.weak_text_color = Some(MUTED);
        v.slider_trailing_fill = true;
        v.interact_cursor = Some(egui::CursorIcon::PointingHand);
        let r = CornerRadius::same(5);
        let w = &mut v.widgets;
        for (st, fill, stroke) in [
            (&mut w.noninteractive, BG, BORDER),
            (&mut w.inactive, RAISED, BORDER),
            (&mut w.hovered, HOVER, Color32::from_rgb(0x45, 0x4C, 0x53)),
            (&mut w.active, HOVER, ACCENT_LIGHT),
            (&mut w.open, HOVER, ACCENT),
        ] {
            st.bg_fill = fill;
            st.weak_bg_fill = fill;
            st.bg_stroke = Stroke::new(1.0, stroke);
            st.fg_stroke = Stroke::new(1.5, FG);
            st.corner_radius = r;
            st.expansion = 0.0;
        }
    });
}
