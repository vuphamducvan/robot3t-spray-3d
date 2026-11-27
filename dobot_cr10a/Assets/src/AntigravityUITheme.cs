using System;
using UnityEngine;

/// <summary>
/// Bộ Theme giao diện công nghiệp Robot3T (Trắng xám - Đen - Xanh dương đậm - Cam).
/// Tối ưu độ tương phản cao, gọn gàng, không rối mắt cho màn hình điều khiển Dobot CR10A.
/// </summary>
public static class AntigravityUITheme
{
    private static bool initialized = false;

    // Bảng màu chủ đạo: Trắng xám (#F4F6F9 / #FFFFFF), Đen (#111827), Xanh dương đậm (#0F2C59), Cam (#EA580C)
    public static readonly Color ColorBgDarkest    = new Color(0.07f, 0.09f, 0.15f, 0.96f); // #111827 Đen than (thanh camera đáy)
    public static readonly Color ColorBgHeader     = new Color(0.06f, 0.17f, 0.35f, 0.99f); // #0F2C59 Xanh dương đậm (header trên)
    public static readonly Color ColorBgStrip      = new Color(0.95f, 0.96f, 0.98f, 0.97f); // #F4F6F9 Trắng xám nhạt (dải ribbon)
    public static readonly Color ColorBgDock       = new Color(0.91f, 0.93f, 0.96f, 0.93f); // #E8EDF4 Xám sáng trong nhẹ
    public static readonly Color ColorBgCard       = new Color(0.99f, 0.99f, 1.00f, 0.96f); // #FFFFFF Trắng tinh (card chính)
    public static readonly Color ColorBgCardInner  = new Color(0.92f, 0.94f, 0.97f, 0.96f); // #EBF0F7 Trắng xám (nhóm con)

    public static readonly Color ColorBorder       = new Color(0.78f, 0.82f, 0.88f, 1.00f); // #C7D1E0 Viền xám rõ
    public static readonly Color ColorBorderCard   = new Color(0.72f, 0.77f, 0.84f, 1.00f); // #B8C4D6 Viền card
    public static readonly Color ColorBorderActive = new Color(0.92f, 0.35f, 0.05f, 1.00f); // #EA580C Cam công nghiệp

    public static readonly Color ColorTextPrimary  = new Color(0.07f, 0.09f, 0.15f, 1.00f); // #111827 Đen đậm
    public static readonly Color ColorTextMuted    = new Color(0.30f, 0.35f, 0.43f, 1.00f); // #4D596E Xám than
    public static readonly Color ColorTextCyan     = new Color(0.06f, 0.17f, 0.35f, 1.00f); // #0F2C59 Xanh dương đậm (tiêu đề / nhấn)
    public static readonly Color ColorTextGreen    = new Color(0.05f, 0.45f, 0.32f, 1.00f); // #0D7352 Xanh lục đậm (trạng thái đạt)
    public static readonly Color ColorTextYellow   = new Color(0.92f, 0.35f, 0.05f, 1.00f); // #EA580C Cam nổi bật
    public static readonly Color ColorTextRed      = new Color(0.80f, 0.15f, 0.15f, 1.00f); // #CC2626 Đỏ cảnh báo

    public static Texture2D TexBgHeader;
    public static Texture2D TexBgStrip;
    public static Texture2D TexBgDock;
    public static Texture2D TexBgCard;
    public static Texture2D TexBgCardInner;
    public static Texture2D TexBorder;
    public static Texture2D TexBtnNormal;
    public static Texture2D TexBtnHover;
    public static Texture2D TexBtnActive;
    public static Texture2D TexBtnPrimaryNormal;
    public static Texture2D TexBtnPrimaryHover;
    public static Texture2D TexBtnNavyNormal;
    public static Texture2D TexBtnNavyHover;
    public static Texture2D TexTabActive;
    public static Texture2D TexTabInactive;
    public static Texture2D TexBadgeGreen;
    public static Texture2D TexBadgeBlue;
    public static Texture2D TexInput;
    public static Texture2D TexSliderTrack;
    public static Texture2D TexSliderThumb;

    public static GUIStyle StyleHeaderTitle;
    public static GUIStyle StyleTabActive;
    public static GUIStyle StyleTabInactive;
    public static GUIStyle StyleButton;
    public static GUIStyle StylePrimaryButton;
    public static GUIStyle StyleNavyButton;
    public static GUIStyle StyleCloseButton;
    public static GUIStyle StyleCardHeader;
    public static GUIStyle StyleSectionLabel;
    public static GUIStyle StyleBadgeGreen;
    public static GUIStyle StyleBadgeBlue;
    public static GUIStyle StyleTextField;
    public static GUIStyle StyleToggle;
    public static GUIStyle StyleLabelPrimary;
    public static GUIStyle StyleLabelMuted;
    public static GUIStyle StyleLabelCyan;
    public static GUIStyle StyleLabelGreen;
    public static GUIStyle StyleLabelYellow;
    public static GUIStyle StyleLabelRed;

    public static void EnsureInitialized()
    {
        if (initialized && TexBgHeader != null)
        {
            ApplyGlobalSkin();
            return;
        }

        Color navyDark     = new Color(0.06f, 0.17f, 0.35f, 1.0f); // #0F2C59
        Color navyHover    = new Color(0.11f, 0.27f, 0.52f, 1.0f); // #1C4585
        Color orangeMain   = new Color(0.92f, 0.35f, 0.05f, 1.0f); // #EA580C
        Color orangeHover  = new Color(0.78f, 0.27f, 0.04f, 1.0f); // #C7450A
        Color btnLightBg   = new Color(0.99f, 0.99f, 1.00f, 1.0f); // #FFFFFF
        Color btnHoverBg   = new Color(0.88f, 0.91f, 0.96f, 1.0f); // #E0E8F5

        TexBgHeader         = MakeTex(2, 2, ColorBgHeader);
        TexBgStrip          = MakeTex(2, 2, ColorBgStrip);
        TexBgDock           = MakeTex(2, 2, ColorBgDock);
        TexBgCard           = MakeBorderedTex(ColorBgCard, ColorBorderCard);
        TexBgCardInner      = MakeBorderedTex(ColorBgCardInner, ColorBorder);
        TexBorder           = MakeTex(2, 2, ColorBorder);

        TexBtnNormal        = MakeBorderedTex(btnLightBg, ColorBorder);
        TexBtnHover         = MakeBorderedTex(btnHoverBg, navyDark);
        TexBtnActive        = MakeTex(2, 2, navyDark);

        TexBtnPrimaryNormal = MakeTex(2, 2, orangeMain);
        TexBtnPrimaryHover  = MakeTex(2, 2, orangeHover);

        TexBtnNavyNormal    = MakeTex(2, 2, navyDark);
        TexBtnNavyHover     = MakeTex(2, 2, navyHover);

        TexTabActive        = MakeTex(2, 2, orangeMain);
        TexTabInactive      = MakeTex(2, 2, new Color(0.10f, 0.24f, 0.46f, 0.90f));

        TexBadgeGreen       = MakeBorderedTex(new Color(0.90f, 0.97f, 0.94f, 1.0f), new Color(0.45f, 0.78f, 0.65f, 1.0f));
        TexBadgeBlue        = MakeBorderedTex(new Color(0.91f, 0.94f, 0.99f, 1.0f), new Color(0.55f, 0.68f, 0.88f, 1.0f));

        TexInput            = MakeBorderedTex(Color.white, ColorBorderCard);
        TexSliderTrack      = MakeTex(2, 2, ColorBorder);
        TexSliderThumb      = MakeTex(2, 2, orangeMain);

        StyleHeaderTitle = new GUIStyle(GUI.skin.label)
        {
            fontSize = 14,
            fontStyle = FontStyle.Bold,
            alignment = TextAnchor.MiddleLeft,
            normal = { textColor = Color.white }
        };

        StyleTabActive = new GUIStyle(GUI.skin.button)
        {
            fontSize = 11,
            fontStyle = FontStyle.Bold,
            alignment = TextAnchor.MiddleCenter,
            normal = { background = TexTabActive, textColor = Color.white },
            hover = { background = TexBtnPrimaryHover, textColor = Color.white },
            active = { background = TexBtnPrimaryHover, textColor = Color.white },
            margin = new RectOffset(2, 2, 2, 2),
            padding = new RectOffset(10, 10, 4, 4)
        };

        StyleTabInactive = new GUIStyle(GUI.skin.button)
        {
            fontSize = 11,
            fontStyle = FontStyle.Normal,
            alignment = TextAnchor.MiddleCenter,
            normal = { background = TexTabInactive, textColor = new Color(0.88f, 0.92f, 0.98f, 1f) },
            hover = { background = TexBtnNavyHover, textColor = Color.white },
            active = { background = TexTabActive, textColor = Color.white },
            margin = new RectOffset(2, 2, 2, 2),
            padding = new RectOffset(10, 10, 4, 4)
        };

        StyleButton = new GUIStyle(GUI.skin.button)
        {
            fontSize = 11,
            fontStyle = FontStyle.Bold,
            alignment = TextAnchor.MiddleCenter,
            normal = { background = TexBtnNormal, textColor = ColorTextPrimary },
            hover = { background = TexBtnHover, textColor = ColorTextCyan },
            active = { background = TexBtnActive, textColor = Color.white },
            border = new RectOffset(2, 2, 2, 2),
            margin = new RectOffset(3, 3, 3, 3),
            padding = new RectOffset(8, 8, 4, 4)
        };

        StylePrimaryButton = new GUIStyle(GUI.skin.button)
        {
            fontSize = 11,
            fontStyle = FontStyle.Bold,
            alignment = TextAnchor.MiddleCenter,
            normal = { background = TexBtnPrimaryNormal, textColor = Color.white },
            hover = { background = TexBtnPrimaryHover, textColor = Color.white },
            active = { background = TexBtnPrimaryHover, textColor = Color.white },
            margin = new RectOffset(3, 3, 3, 3),
            padding = new RectOffset(8, 8, 4, 4)
        };

        StyleNavyButton = new GUIStyle(GUI.skin.button)
        {
            fontSize = 11,
            fontStyle = FontStyle.Bold,
            alignment = TextAnchor.MiddleCenter,
            normal = { background = TexBtnNavyNormal, textColor = Color.white },
            hover = { background = TexBtnNavyHover, textColor = Color.white },
            active = { background = TexBtnNavyHover, textColor = Color.white },
            margin = new RectOffset(3, 3, 3, 3),
            padding = new RectOffset(8, 8, 4, 4)
        };

        StyleCloseButton = new GUIStyle(GUI.skin.button)
        {
            fontSize = 11,
            fontStyle = FontStyle.Bold,
            alignment = TextAnchor.MiddleCenter,
            normal = { background = TexBtnNormal, textColor = ColorTextMuted },
            hover = { background = MakeTex(2, 2, new Color(0.80f, 0.16f, 0.16f, 1f)), textColor = Color.white },
            active = { background = MakeTex(2, 2, new Color(0.90f, 0.20f, 0.20f, 1f)), textColor = Color.white },
            border = new RectOffset(2, 2, 2, 2),
            margin = new RectOffset(2, 2, 2, 2),
            padding = new RectOffset(2, 2, 2, 2)
        };

        StyleCardHeader = new GUIStyle(GUI.skin.label)
        {
            fontSize = 12,
            fontStyle = FontStyle.Bold,
            normal = { textColor = ColorTextCyan },
            margin = new RectOffset(2, 2, 2, 4)
        };

        StyleSectionLabel = new GUIStyle(GUI.skin.label)
        {
            fontSize = 9,
            fontStyle = FontStyle.Bold,
            alignment = TextAnchor.MiddleCenter,
            normal = { textColor = ColorTextMuted }
        };

        StyleBadgeGreen = new GUIStyle(GUI.skin.box)
        {
            fontSize = 10,
            fontStyle = FontStyle.Bold,
            alignment = TextAnchor.MiddleCenter,
            normal = { background = TexBadgeGreen, textColor = ColorTextGreen },
            border = new RectOffset(2, 2, 2, 2),
            padding = new RectOffset(8, 8, 4, 4)
        };

        StyleBadgeBlue = new GUIStyle(GUI.skin.box)
        {
            fontSize = 10,
            fontStyle = FontStyle.Bold,
            alignment = TextAnchor.MiddleCenter,
            normal = { background = TexBadgeBlue, textColor = ColorTextCyan },
            border = new RectOffset(2, 2, 2, 2),
            padding = new RectOffset(8, 8, 4, 4)
        };

        StyleTextField = new GUIStyle(GUI.skin.textField)
        {
            fontSize = 11,
            alignment = TextAnchor.MiddleLeft,
            normal = { background = TexInput, textColor = ColorTextPrimary },
            focused = { background = TexInput, textColor = ColorTextPrimary },
            border = new RectOffset(2, 2, 2, 2),
            padding = new RectOffset(6, 6, 3, 3)
        };

        StyleToggle = new GUIStyle(GUI.skin.toggle)
        {
            fontSize = 11,
            fontStyle = FontStyle.Bold,
            normal = { textColor = ColorTextPrimary },
            hover = { textColor = ColorTextCyan },
            onNormal = { textColor = ColorTextYellow },
            onHover = { textColor = ColorTextYellow }
        };

        StyleLabelPrimary = new GUIStyle(GUI.skin.label) { fontSize = 11, normal = { textColor = ColorTextPrimary } };
        StyleLabelMuted   = new GUIStyle(GUI.skin.label) { fontSize = 11, normal = { textColor = ColorTextMuted } };
        StyleLabelCyan    = new GUIStyle(GUI.skin.label) { fontSize = 11, fontStyle = FontStyle.Bold, normal = { textColor = ColorTextCyan } };
        StyleLabelGreen   = new GUIStyle(GUI.skin.label) { fontSize = 11, fontStyle = FontStyle.Bold, normal = { textColor = ColorTextGreen } };
        StyleLabelYellow  = new GUIStyle(GUI.skin.label) { fontSize = 11, fontStyle = FontStyle.Bold, normal = { textColor = ColorTextYellow } };
        StyleLabelRed     = new GUIStyle(GUI.skin.label) { fontSize = 11, fontStyle = FontStyle.Bold, normal = { textColor = ColorTextRed } };

        initialized = true;
        ApplyGlobalSkin();
    }

    public static void ApplyGlobalSkin()
    {
        if (GUI.skin == null) return;
        GUI.skin.label.normal.textColor = ColorTextPrimary;
        GUI.skin.box.normal.textColor = ColorTextPrimary;
        GUI.skin.toggle.normal.textColor = ColorTextPrimary;
        GUI.skin.toggle.onNormal.textColor = ColorTextYellow;
        GUI.skin.horizontalSlider.normal.background = TexSliderTrack;
        GUI.skin.horizontalSliderThumb.normal.background = TexSliderThumb;
    }

    private static Texture2D MakeTex(int width, int height, Color col)
    {
        Color[] pix = new Color[width * height];
        for (int i = 0; i < pix.Length; ++i) pix[i] = col;
        Texture2D result = new Texture2D(width, height)
        {
            hideFlags = HideFlags.DontSave
        };
        result.SetPixels(pix);
        result.Apply();
        return result;
    }

    private static Texture2D MakeBorderedTex(Color fill, Color border)
    {
        const int size = 12;
        Texture2D tex = new Texture2D(size, size) { hideFlags = HideFlags.DontSave };
        Color[] pix = new Color[size * size];
        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                bool isEdge = x == 0 || y == 0 || x == size - 1 || y == size - 1;
                pix[y * size + x] = isEdge ? border : fill;
            }
        }
        tex.SetPixels(pix);
        tex.Apply();
        return tex;
    }

    public static GUIStyle CardBoxStyle()
    {
        EnsureInitialized();
        return new GUIStyle(GUI.skin.box)
        {
            normal = { background = TexBgCard, textColor = ColorTextPrimary },
            border = new RectOffset(2, 2, 2, 2),
            margin = new RectOffset(0, 0, 5, 5),
            padding = new RectOffset(10, 10, 8, 8)
        };
    }

    public static GUIStyle InnerBoxStyle()
    {
        EnsureInitialized();
        return new GUIStyle(GUI.skin.box)
        {
            normal = { background = TexBgCardInner, textColor = ColorTextPrimary },
            border = new RectOffset(2, 2, 2, 2),
            margin = new RectOffset(2, 2, 2, 2),
            padding = new RectOffset(8, 8, 6, 6)
        };
    }

    public static bool RibbonTab(string text, bool isCurrent, float width = 145f, float height = 30f)
    {
        EnsureInitialized();
        GUIStyle style = isCurrent ? StyleTabActive : StyleTabInactive;
        return GUILayout.Button(text, style, GUILayout.Width(width), GUILayout.Height(height));
    }

    public static bool Button(string text, float height = 30f, float width = 0f)
    {
        EnsureInitialized();
        if (width > 0f)
            return GUILayout.Button(text, StyleButton, GUILayout.Width(width), GUILayout.Height(height));
        return GUILayout.Button(text, StyleButton, GUILayout.Height(height));
    }

    public static bool PrimaryButton(string text, float height = 30f, float width = 0f)
    {
        EnsureInitialized();
        if (width > 0f)
            return GUILayout.Button(text, StylePrimaryButton, GUILayout.Width(width), GUILayout.Height(height));
        return GUILayout.Button(text, StylePrimaryButton, GUILayout.Height(height));
    }
}
