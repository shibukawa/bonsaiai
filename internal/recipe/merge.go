package recipe

import "reflect"

// MergeModel is base with the fields over writes written over it, base and over left as they
// are: a layer's recipe of a model (the machine's or the user's model-recipes.yaml, models.yaml's
// recipe:), or a model's over that of the model it extends. The rule is compose's extends': a
// table (apple, amd, convert, variants, extra) is merged key by key, a list (args, prebuild,
// finish, skip) is replaced whole, and a value is replaced when written (not zero: a layer cannot
// set a number back to 0 or a flag back to false).
func MergeModel(base, over Model) Model {
	out := clone(reflect.ValueOf(base)).Interface().(Model)
	mergeValue(reflect.ValueOf(&out).Elem(), reflect.ValueOf(over))
	return out
}

// mergeValue writes what src gives over dst, which is settable and holds no value shared with
// another (clone).
func mergeValue(dst, src reflect.Value) {
	switch src.Kind() {
	case reflect.Pointer:
		if src.IsNil() {
			return
		}
		if dst.IsNil() {
			dst.Set(clone(src))
			return
		}
		mergeValue(dst.Elem(), src.Elem())
	case reflect.Struct:
		for i := range src.NumField() {
			if dst.Type().Field(i).IsExported() {
				mergeValue(dst.Field(i), src.Field(i))
			}
		}
	case reflect.Map:
		if src.IsNil() {
			return
		}
		if dst.IsNil() {
			dst.Set(clone(src))
			return
		}
		for it := src.MapRange(); it.Next(); {
			v := it.Value()
			old := dst.MapIndex(it.Key())
			if !old.IsValid() || !mergeable(v.Kind()) {
				dst.SetMapIndex(it.Key(), clone(v))
				continue
			}
			nv := reflect.New(old.Type()).Elem()
			nv.Set(old)
			mergeValue(nv, v)
			dst.SetMapIndex(it.Key(), nv)
		}
	default:
		// a list, a value, or an interface's (convert's): replaced when written
		if !src.IsZero() {
			dst.Set(clone(src))
		}
	}
}

// mergeable reports whether a value of a table of kind k is merged into the one before it, not
// replaced.
func mergeable(k reflect.Kind) bool {
	return k == reflect.Struct || k == reflect.Pointer || k == reflect.Map
}

// clone is a deep copy of v.
func clone(v reflect.Value) reflect.Value {
	out := reflect.New(v.Type()).Elem()
	switch v.Kind() {
	case reflect.Pointer:
		if !v.IsNil() {
			p := reflect.New(v.Type().Elem())
			p.Elem().Set(clone(v.Elem()))
			out.Set(p)
		}
	case reflect.Interface:
		if !v.IsNil() {
			out.Set(clone(v.Elem()))
		}
	case reflect.Struct:
		out.Set(v)
		for i := range v.NumField() {
			if v.Type().Field(i).IsExported() {
				out.Field(i).Set(clone(v.Field(i)))
			}
		}
	case reflect.Slice:
		if !v.IsNil() {
			s := reflect.MakeSlice(v.Type(), v.Len(), v.Len())
			for i := range v.Len() {
				s.Index(i).Set(clone(v.Index(i)))
			}
			out.Set(s)
		}
	case reflect.Map:
		if !v.IsNil() {
			m := reflect.MakeMapWithSize(v.Type(), v.Len())
			for it := v.MapRange(); it.Next(); {
				m.SetMapIndex(it.Key(), clone(it.Value()))
			}
			out.Set(m)
		}
	default:
		out.Set(v)
	}
	return out
}
